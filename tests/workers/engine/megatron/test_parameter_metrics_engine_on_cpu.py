# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""Execute real Megatron/BaseEngine step methods with a small CPU optimizer."""

import ast
import builtins
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl.utils.megatron.hidden_state_metrics import HiddenStateMetricsCollector
from verl.utils.megatron.parameter_metrics import ParameterMetricsCollector


def _engine_class():
    root = Path(__file__).resolve().parents[4]
    base_path = root / "verl/workers/engine/base.py"
    base = next(
        node
        for node in ast.parse(base_path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "BaseEngine"
    )
    train = next(node for node in base.body if isinstance(node, ast.FunctionDef) and node.name == "train_batch")
    namespace = dict(TensorDict=object, Callable=object, Any=object, maybe_fix_3d_position_ids=lambda data: None)
    exec(compile(ast.Module(body=[train], type_ignores=[]), str(base_path), "exec"), namespace)
    fake_base = type("FakeBaseEngine", (), {"train_batch": namespace["train_batch"]})

    path = root / "verl/workers/engine/megatron/transformer_impl.py"
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "MegatronEngine"
    )
    cls.bases = [ast.Name(id="FakeBaseEngine", ctx=ast.Load())]
    cls.decorator_list = []
    forward_backward = next(
        node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward_backward_batch"
    )
    # Execute the real scheduler's forward-step construction without importing
    # CUDA/model construction dependencies or replacing the observed wrapper.
    scheduled = ast.parse("def _scheduled_forward_step(self):\n    pass").body[0]
    scheduled.body = ast.parse("loss_function = None\npostprocess_micro_batch_func = None").body
    scheduled.body += [
        node
        for node in forward_backward.body
        if (
            isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("forward_step", "hidden_collector")
        )
        or (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "hidden_collector"
        )
    ]
    scheduled.body.append(ast.Return(value=ast.Name(id="forward_step", ctx=ast.Load())))
    cls.body = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in ("train_batch", "optimizer_step")
    ]
    cls.body.append(scheduled)
    reset = Mock()

    def import_dependency(name, *args, **kwargs):
        if name == "megatron.core.distributed.finalize_model_grads":
            return SimpleNamespace(reset_model_temporary_tensors=reset)
        return builtins.__import__(name, *args, **kwargs)

    namespace.update(
        FakeBaseEngine=fake_base,
        ParameterMetricsCollector=ParameterMetricsCollector,
        HiddenStateMetricsCollector=HiddenStateMetricsCollector,
        nullcontext=nullcontext,
        partial=partial,
        megatron_unique_parameter=lambda parameter, sharded: True,
        get_megatron_module_device=lambda module: "cpu",
        __builtins__={**vars(builtins), "__import__": import_dependency},
    )
    tree = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    exec(compile(tree, str(path), "exec"), namespace)
    return namespace[cls.name], reset


class _Optimizer:
    def __init__(self, model):
        self.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        self.calls = 0

    def prepare_grads(self):
        self.calls += 1
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                parameter.grad = parameter.main_grad.clone() / 4
        return False

    def step(self):
        self.prepare_grads()
        parameters = self.optimizer.param_groups[0]["params"]
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1)
        self.optimizer.step()
        return True, norm.item(), 0


@pytest.mark.parametrize("interval", [0, 2])
def test_optimizer_metrics_reach_worker_output_at_configured_intervals(interval):
    cls, reset = _engine_class()
    engine = cls()
    model = torch.nn.Linear(2, 1)
    for parameter in model.parameters():
        parameter.main_grad = torch.full_like(parameter, 4)
    engine.module = [model]
    engine.optimizer = _Optimizer(model)
    engine.tf_config = object()
    engine.engine_config = SimpleNamespace(
        parameter_metrics_interval=interval,
        parameter_metrics_include=["*"],
        gradient_metrics_include=["*"],
        update_metrics_include=["*"],
        parameter_metrics_chunk_size=2,
        hidden_state_metrics_interval=0,
        hidden_state_metrics_include=[],
    )
    engine.optimizer_zero_grad = engine.optimizer.optimizer.zero_grad
    engine.is_mp_src_rank_with_outputs = lambda: True
    engine.forward_backward_batch = lambda *args, **kwargs: {"metrics": {}, "loss": [0], "model_output": {}}
    for step in range(1, 5):
        output = engine.train_batch({}, loss_function=lambda **kwargs: None)
        metrics = output["metrics"]
        assert metrics["grad_norm"] == pytest.approx(3**0.5)
        sampled = interval > 0 and (step == 1 or step % interval == 0)
        assert ("param_mean/model" in metrics) == sampled
        if sampled:
            assert metrics["grad_absmax/model"] == [1]
            assert metrics["update_absmax/model"][0] == pytest.approx(0.1 / (3**0.5 + 1e-6), abs=1e-7)
            assert all(
                f"{family}_{stat}/model" in metrics
                for family in ("param", "grad", "update")
                for stat in ("mean", "absmax", "mean_abs", "rms", "l1", "l2")
            )
    assert engine.optimizer.calls == 4
    assert reset.call_count == 4
    assert "prepare_grads" not in vars(engine.optimizer)


@pytest.mark.parametrize("hidden_interval", [0, 3])
@pytest.mark.parametrize("hidden_include", [[], ["model"]])
def test_hidden_collection_uses_real_scheduled_forward_and_independent_intervals(hidden_interval, hidden_include):
    cls, _ = _engine_class()
    engine = cls()
    model = torch.nn.Linear(2, 1)
    for parameter in model.parameters():
        parameter.main_grad = torch.ones_like(parameter)
    engine.module = [model]
    engine.optimizer = _Optimizer(model)
    engine.tf_config = object()
    engine.engine_config = SimpleNamespace(
        parameter_metrics_interval=2,
        parameter_metrics_include=[],
        gradient_metrics_include=["model"],
        update_metrics_include=[],
        parameter_metrics_chunk_size=2,
        hidden_state_metrics_interval=hidden_interval,
        hidden_state_metrics_include=hidden_include,
    )
    engine.optimizer_zero_grad = engine.optimizer.optimizer.zero_grad
    engine.is_mp_src_rank_with_outputs = lambda: True
    engine.forward_step = lambda **kwargs: model(torch.ones(1, 2))

    def forward_backward(*args, **kwargs):
        output = engine._scheduled_forward_step()()
        output.sum().backward()
        # A subsequent forward outside the scheduled wrapper stands in for
        # backward recomputation. It must not add another observation.
        model(torch.full((1, 2), 999.0))
        return {"metrics": {}, "loss": [0], "model_output": {}}

    engine.forward_backward_batch = forward_backward
    for step in range(1, 5):
        output = engine.train_batch({}, loss_function=lambda **kwargs: None)
        metrics = output["metrics"]
        expected_hidden = bool(hidden_include) and hidden_interval > 0 and (step == 1 or step % hidden_interval == 0)
        assert ("hidden_state_mean/model" in metrics) == expected_hidden
        if expected_hidden:
            assert metrics["hidden_state_l1/model"] == pytest.approx([abs(metrics["hidden_state_mean/model"][0])])
        assert ("grad_mean/model" in metrics) == (step == 1 or step % 2 == 0)
        assert not any(key.startswith(("param_", "update_")) for key in metrics)
        assert engine._hidden_state_metrics_collector is None
        assert not model._forward_hooks


def test_training_failure_also_removes_hidden_hooks():
    cls, _ = _engine_class()
    engine = cls()
    model = torch.nn.Linear(2, 1)
    engine.module = [model]
    engine.engine_config = SimpleNamespace(
        hidden_state_metrics_interval=1, hidden_state_metrics_include=["model"], parameter_metrics_chunk_size=2
    )
    engine.optimizer_zero_grad = lambda: None

    def fail(*args, **kwargs):
        assert model._forward_hooks
        raise RuntimeError("forward failed")

    engine.forward_backward_batch = fail
    with pytest.raises(RuntimeError, match="forward failed"):
        engine.train_batch({}, loss_function=None)
    assert not model._forward_hooks
    assert engine._hidden_state_metrics_collector is None
