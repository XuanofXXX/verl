# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
import contextlib
import importlib.util
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "verl/workers/rollout/vllm_rollout"
spec = importlib.util.spec_from_file_location("weight_sync_probe", SOURCE / "weight_sync_probe.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
WeightSyncProbe = module.WeightSyncProbe


class Model:
    def __init__(self, params, skip_load=False):
        self.params = params
        self.skip_load = skip_load

    def named_parameters(self):
        return self.params.items()

    def load_weights(self, weights):
        if not self.skip_load:
            for name, value in weights:
                local = WeightSyncProbe._local_name(name, self.params)
                self.params[local].copy_(value)


def test_readback_snapshots_bucket_and_checks_final_storage():
    name = "model.layers.0.mlp.gate.weight"
    incoming = torch.arange(24).reshape(4, 6).float()
    model = Model({name: torch.zeros_like(incoming, dtype=torch.bfloat16)})
    probe = WeightSyncProbe(model, 0, 1)
    probe.capture([(name, incoming)])
    model.load_weights([(name, incoming)])
    incoming.fill_(-123)  # The next IPC bucket reuses the receive buffer.
    assert probe.finish()["sampled_elements"] == 24
    model.params[name] = model.params[name].clone()  # Post-load code may replace storage.
    model.params[name][0, 0] = -1
    with pytest.raises(RuntimeError, match="readback failed"):
        probe.finish()


@pytest.mark.parametrize("rank", [0, 1, 7])
@pytest.mark.parametrize("suffix", ["A_log", "dt_bias"])
def test_gdn_tp_shard_and_vl_name_mapping(rank, suffix):
    source = "model.language_model.layers.0.linear_attn." + suffix
    target = "language_model.model.layers.0.linear_attn." + suffix
    incoming = torch.arange(32).float()
    model = Model({target: incoming.chunk(8)[rank].clone()})
    probe = WeightSyncProbe(model, rank, 8)
    probe.capture([(source, incoming)])
    assert probe.finish()["parameters"] == 1
    model.params[target].copy_(incoming.chunk(8)[(rank + 1) % 8])
    with pytest.raises(RuntimeError):
        probe.finish()


@pytest.mark.parametrize("failure", ["missing", "shape", "nan", "empty"])
def test_probe_does_not_report_false_success(failure):
    name = "model.layers.0.linear_attn.norm.weight"
    model = Model({name: torch.ones(4)})
    probe = WeightSyncProbe(model, 0, 1)
    if failure != "empty":
        if failure == "missing":
            model.params.clear()
        probe.capture([(name, torch.ones(3 if failure == "shape" else 4))])
    if failure == "nan":
        model.params[name][0] = float("nan")
    with pytest.raises(RuntimeError):
        probe.finish()


def _actual_loader_method():
    # Execute the real worker method without importing CUDA-only vLLM dependencies.
    tree = ast.parse((SOURCE / "utils.py").read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_update_weights")
    scope = {
        "torch": torch,
        "logger": logging.getLogger(__name__),
        "split_buffer_updates": lambda model, weights: (weights, [], {}),
        "is_quantized_model": lambda config: False,
        "drop_tied_alias_updates": lambda model, weights: weights,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE / "utils.py"), "exec"), scope)
    return scope["_update_weights"]


@pytest.mark.parametrize("skip_load", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
def test_actual_worker_hook_detects_skipped_load(enabled, skip_load):
    name = "model.layers.0.mlp.gate.weight"
    model = Model({name: torch.zeros(4, 4)}, skip_load=skip_load)
    probe = WeightSyncProbe(model, 0, 1) if enabled else None
    worker = SimpleNamespace(
        model_runner=SimpleNamespace(model=model, vllm_config=None),
        _weight_sync_probe=probe,
        _iter_all_models=lambda: [model],
        _apply_buffer_updates_all_models=lambda *args: 0,
    )
    _actual_loader_method()(worker, [(name, torch.ones(4, 4))], None, True)
    if enabled and skip_load:
        with pytest.raises(RuntimeError):
            probe.finish()
    elif enabled:
        assert probe.finish()["parameters"] == 1


def test_sample_count_is_bounded():
    name = "model.layers.0.mlp.gate.weight"
    model = Model({name: torch.zeros(1024, 1024)})
    probe = WeightSyncProbe(model, 0, 1)
    probe.capture([(name, model.params[name])])
    assert probe.finish()["sampled_elements"] == 128


def test_missing_received_parameter_fails_coverage():
    gate = "model.layers.0.mlp.gate.weight"
    norm = "model.layers.0.linear_attn.norm.weight"
    model = Model({gate: torch.ones(4, 4), norm: torch.ones(4)})
    probe = WeightSyncProbe(model, 0, 1)
    probe.capture([(gate, torch.ones(4, 4))])
    with pytest.raises(RuntimeError):
        probe.finish()
    assert any(norm in error for error in probe.errors)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("corrupt_after_load", [False, True])
def test_actual_ipc_lifecycle_checks_after_receive_and_postprocess(enabled, corrupt_after_load):
    tree = ast.parse((SOURCE / "utils.py").read_text())
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "update_weights_from_ipc")

    class RemoveImports(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            return None  # Supply GPU dependencies explicitly below; execute the actual control flow.

    method = RemoveImports().visit(method)
    name = "model.layers.0.mlp.gate.weight"
    model = Model({name: torch.zeros(4, 4)})
    events = []

    class Probe(WeightSyncProbe):
        def finish(self):
            assert events == ["receiver_returned", "postprocess"]
            events.append("verify")
            return super().finish()

    class Receiver:
        def __init__(self, **kwargs):
            pass

        def receive_weights(self, on_bucket_received):
            on_bucket_received([(name, torch.ones(4, 4))], True)
            events.append("receiver_returned")

    def postprocess(*args):
        events.append("postprocess")
        if corrupt_after_load:
            model.params[name].zero_()

    scope = {
        "os": SimpleNamespace(getenv=lambda *args: "1" if enabled else "0"),
        "torch": torch,
        "get_tensor_model_parallel_rank": lambda: 0,
        "get_tensor_model_parallel_world_size": lambda: 1,
        "WeightSyncProbe": Probe,
        "is_quantized_model": lambda config: False,
        "patch_vllm_moe_model_weight_loader": lambda model: None,
        "stage_unquantized_moe_params": lambda model: [],
        "BucketedWeightReceiver": Receiver,
        "fold_unquantized_moe_params": lambda layers: contextlib.nullcontext(),
        "process_weights_after_loading": postprocess,
    }
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(SOURCE / "utils.py"), "exec"), scope)
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        _is_qat_model=False,
        _is_modelopt_qat=False,
        model_runner=SimpleNamespace(model=model, vllm_config=None),
        _iter_all_models=lambda: [model],
        _iter_all_models_with_config=lambda: [(model, None)],
        _get_zmq_handle=lambda: "unused",
        _apply_buffer_updates_all_models=lambda *args: 0,
    )
    worker._update_weights = lambda *args, **kwargs: _actual_loader_method()(worker, *args, **kwargs)
    if enabled and corrupt_after_load:
        with pytest.raises(RuntimeError):
            scope["update_weights_from_ipc"](worker)
    else:
        scope["update_weights_from_ipc"](worker)
    assert events == ["receiver_returned", "postprocess"] + (["verify"] if enabled else [])
    assert worker._weight_sync_probe is None
