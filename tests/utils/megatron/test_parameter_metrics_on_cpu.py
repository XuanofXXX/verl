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

"""Numerical, shard-ownership and optimizer-hook tests for model diagnostics."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from verl.utils.megatron.parameter_metrics import (
    ParameterMetricsCollector,
    module_parameter_names,
    optimizer_parameter_shards,
    reduce_parameter_moments,
    tensor_moments,
)


class PreparedOptimizer:
    """CPU mixed-precision optimizer with Megatron's prepare/clip/step order."""

    def __init__(self, model):
        self.float16_groups = [list(model.parameters())]
        self.fp32_from_float16_groups = [[nn.Parameter(p.float().detach().clone()) for p in model.parameters()]]
        self.fp32_from_fp32_groups = []
        self.optimizer = torch.optim.AdamW(self.fp32_from_float16_groups[0], lr=1e-3, weight_decay=0.1)
        self.prepare_calls = 0

    def prepare_grads(self):
        self.prepare_calls += 1
        for model, main in zip(self.float16_groups[0], self.fp32_from_float16_groups[0], strict=True):
            main.grad = model.main_grad.float().clone() / 8
        return False

    @torch.no_grad()
    def step(self):
        self.prepare_grads()
        norm = torch.nn.utils.clip_grad_norm_(self.fp32_from_float16_groups[0], 1.0)
        self.optimizer.step()
        for model, main in zip(self.float16_groups[0], self.fp32_from_float16_groups[0], strict=True):
            model.copy_(main)
        return True, norm.item(), 0


def make_model():
    model = nn.Module()
    model.proj = nn.Linear(2, 2, dtype=torch.bfloat16)
    with torch.no_grad():
        model.proj.weight.copy_(torch.tensor([[-2.0, 1.0], [3.0, 4.0]]))
        model.proj.bias.copy_(torch.tensor([-1.0, 2.0]))
    model.proj.weight.main_grad = torch.tensor([[0.5, -1.0], [2.0, -3.0]]) * 8
    model.proj.bias.main_grad = torch.tensor([4.0, -5.0]) * 8
    return model


@pytest.mark.parametrize("chunk_size", [1, 2, 100])
def test_all_six_statistics_and_preclip_gradients_match_analytic_values(chunk_size):
    model = make_model()
    optimizer = PreparedOptimizer(model)
    collector = ParameterMetricsCollector([model], optimizer, chunk_size=chunk_size)
    before = torch.cat([p.detach().flatten().double() for p in optimizer.fp32_from_float16_groups[0]])
    with collector.observe():
        optimizer.step()
    metrics = {key: value[0] for key, value in collector.finish().items()}

    expected_param = dict(mean=7 / 6, absmax=4, mean_abs=13 / 6, rms=math.sqrt(35 / 6), l1=13, l2=math.sqrt(35))
    expected_grad = dict(
        mean=-2.5 / 6, absmax=5, mean_abs=15.5 / 6, rms=math.sqrt(55.25 / 6), l1=15.5, l2=math.sqrt(55.25)
    )
    for family, expected in (("param", expected_param), ("grad", expected_grad)):
        for name, value in expected.items():
            assert metrics[f"{family}_{name}/proj"] == pytest.approx(value)

    after = torch.cat([p.detach().flatten().double() for p in optimizer.fp32_from_float16_groups[0]])
    delta = after - before
    expected_update = dict(
        mean=delta.mean(),
        absmax=delta.abs().max(),
        mean_abs=delta.abs().mean(),
        rms=delta.square().mean().sqrt(),
        l1=delta.abs().sum(),
        l2=delta.norm(),
    )
    for name, value in expected_update.items():
        assert metrics[f"update_{name}/proj"] == pytest.approx(value.item())
    assert metrics["update_relative_l2/proj"] == pytest.approx(delta.norm().item() / math.sqrt(35))
    assert metrics["grad_l2_fraction/proj"] == 1
    assert optimizer.prepare_calls == 1
    assert "prepare_grads" not in vars(optimizer)
    assert not collector.snapshots
    assert collector.statistics["update"]["proj"].device.type == "cpu"


def test_observation_preserves_adam_state_weight_decay_and_clipping():
    model, reference = make_model(), make_model()
    optimizer, reference_optimizer = PreparedOptimizer(model), PreparedOptimizer(reference)
    for _ in range(3):
        collector = ParameterMetricsCollector([model], optimizer)
        with collector.observe():
            optimizer.step()
        collector.finish()
        reference_optimizer.step()
        for observed, expected in zip(
            optimizer.fp32_from_float16_groups[0], reference_optimizer.fp32_from_float16_groups[0], strict=True
        ):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)
            for key, value in optimizer.optimizer.state[observed].items():
                torch.testing.assert_close(value, reference_optimizer.optimizer.state[expected][key], rtol=0, atol=0)


def test_plain_optimizer_and_module_glob_filter():
    model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.ones(1, 2)).sum().backward()
    collector = ParameterMetricsCollector([model], optimizer, include=["0"])
    with collector.observe():
        optimizer.step()
    metrics = collector.finish()
    assert "param_mean/0" in metrics and "update_l2/0" in metrics
    assert not any(key.endswith("/1") for key in metrics)


def test_independent_family_filters_only_snapshot_update_modules():
    model = nn.Sequential(*(nn.Linear(2, 2) for _ in range(4)))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.ones(1, 2)).sum().backward()
    collector = ParameterMetricsCollector(
        [model], optimizer, include=["0"], gradient_include=["1"], update_include=["2"]
    )
    with collector.observe():
        assert {shard.name for shard, _ in collector.snapshots} == {"2"}
        optimizer.step()
    metrics = collector.finish()
    for family, expected in (("param", "0"), ("grad", "1"), ("update", "2")):
        for stat in ("mean", "absmax", "mean_abs", "rms", "l1", "l2"):
            keys = {key for key in metrics if key.startswith(f"{family}_{stat}/")}
            assert keys == {f"{family}_{stat}/{expected}"}
    assert "update_relative_l2/2" in metrics
    assert not any(key.endswith("/3") for key in metrics)
    assert set(collector.statistics["param"]) == {"0", "2"}  # internal update baseline


def test_gradient_only_collection_never_reads_weights_or_snapshots(monkeypatch):
    from verl.utils.megatron.parameter_metrics import ParameterShard

    model = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model(torch.ones(1, 2)).sum().backward()

    def unexpected_weight_read(shard):
        pytest.fail("gradient-only collection read model weights")

    monkeypatch.setattr(ParameterShard, "model_values", unexpected_weight_read)
    collector = ParameterMetricsCollector([model], optimizer, include=[], gradient_include=["model"], update_include=[])
    with collector.observe():
        assert collector.snapshots == []
        optimizer.step()
    metrics = collector.finish()
    assert "grad_absmax/model" in metrics
    assert all(key.startswith("grad_") for key in metrics)


def test_all_empty_lists_disable_tensor_collection():
    model = nn.Linear(2, 1)
    collector = ParameterMetricsCollector(
        [model], torch.optim.SGD(model.parameters(), lr=0.1), include=[], gradient_include=[], update_include=[]
    )
    collector.before_step()
    assert collector.snapshots == []
    assert collector.finish() == {}


@pytest.mark.parametrize("chunk_size", [1, 4, 17])
def test_noncontiguous_moments_use_bounded_chunks(chunk_size):
    from verl.utils.megatron.parameter_metrics import _tensor_chunks

    tensor = torch.arange(120.0).reshape(2, 3, 4, 5).permute(3, 0, 2, 1)
    chunks = list(_tensor_chunks(tensor, chunk_size))
    assert all(chunk.numel() <= chunk_size for chunk in chunks)
    assert sum(chunk.numel() for chunk in chunks) == tensor.numel()
    moments = tensor_moments(tensor, chunk_size)
    assert moments.tolist() == pytest.approx(
        [tensor.numel(), tensor.sum().item(), tensor.abs().sum().item(), tensor.square().sum().item(), 119]
    )


def test_snapshot_and_prepare_override_are_restored_on_failure():
    model = make_model()
    optimizer = PreparedOptimizer(model)
    original_prepare = optimizer.prepare_grads
    optimizer.prepare_grads = original_prepare  # exercise instance-level overrides, too
    collector = ParameterMetricsCollector([model], optimizer)
    with pytest.raises(RuntimeError, match="step failed"), collector.observe():
        optimizer.prepare_grads()
        raise RuntimeError("step failed")
    assert optimizer.prepare_grads is original_prepare
    assert collector.snapshots == []


def test_distributed_optimizer_uses_only_owned_grad_and_weight_ranges():
    model = nn.Module()
    model.weight = nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    model.weight.main_grad = torch.full((6,), 999.0)
    main = nn.Parameter(torch.tensor([3.0, 4.0, 5.0]))
    main.grad = torch.tensor([-1.0, 2.0, -3.0])
    optimizer = SimpleNamespace(
        model_float16_groups=[[model.weight]],
        shard_fp32_from_float16_groups=[[main]],
        model_fp32_groups=[[]],
        shard_fp32_groups=[[]],
        model_param_gbuf_map={model.weight: None},
        distributed_optimizer_instance_id=0,
        _get_model_param_range_map=lambda parameter: {"param": SimpleNamespace(start=2, end=5)},
    )
    collector = ParameterMetricsCollector([model], optimizer)
    collector.before_step()
    with torch.no_grad():
        main.add_(0.25)
    metrics = collector.finish()
    assert metrics["param_mean/model"] == [4]
    assert metrics["param_l1/model"] == [12]
    assert metrics["grad_l1/model"] == [6]
    assert metrics["update_mean/model"] == [0.25]
    assert metrics["update_l1/model"] == [0.75]
    optimizer.distributed_optimizer_instance_id = 1
    assert list(optimizer_parameter_shards(optimizer, module_parameter_names([model]))) == []


def test_global_layer_names_and_grouped_sequential_expert_names_agree():
    chunks = []
    parameters = []
    for layer_number in (1, 21):
        chunk = nn.Module()
        chunk.decoder = nn.Module()
        layer = nn.Module()
        layer.layer_number = layer_number
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.Module()
        layer.mlp.experts.local_experts = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
        chunk.decoder.layers = nn.ModuleList([layer])
        wrapper = nn.Module()
        wrapper.module = chunk
        chunks.append(wrapper)
        parameters.append(layer.mlp.experts.local_experts[1].weight)
    names = module_parameter_names(chunks)
    assert names[parameters[0]] == "decoder.layers.0.mlp.experts"
    assert names[parameters[1]] == "decoder.layers.20.mlp.experts"


@pytest.mark.parametrize("empty_local", [False, True])
def test_parallel_merge_weights_counts_and_squares_instead_of_averaging_norms(monkeypatch, empty_local):
    import verl.utils.megatron.parameter_metrics as module

    local = {family: {} for family in ("param", "grad", "update")}
    if not empty_local:
        local["param"]["proj"] = tensor_moments(torch.tensor([-2.0]))
    remote = tensor_moments(torch.tensor([3.0, 4.0, 5.0]))
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 2)

    def all_gather_object(gathered, names):
        gathered[:] = [names, ["proj"]]

    def all_reduce(tensor, op):
        if op == module.dist.ReduceOp.SUM:
            tensor[0, 0] += remote[:4]
        else:
            tensor[0, 0] = torch.maximum(tensor[0, 0], remote[4])

    monkeypatch.setattr(module.dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(module.dist, "all_reduce", all_reduce)
    metrics = reduce_parameter_moments(local, device="cpu")
    assert metrics["param_mean/proj"] == [4 if empty_local else 2.5]
    assert metrics["param_absmax/proj"] == [5]
    assert metrics["param_l2/proj"][0] == pytest.approx(math.sqrt(50 if empty_local else 54))


def test_chained_and_layerwise_optimizer_ownership_is_preserved():
    model = make_model()
    first, second = PreparedOptimizer(model), PreparedOptimizer(model)
    second.float16_groups, second.fp32_from_float16_groups = [[]], [[]]
    chain = SimpleNamespace(chained_optimizers=[first, second], shard_params=object())
    flags = []

    def is_unique(parameter, sharded):
        flags.append(sharded)
        return parameter is model.proj.weight

    shards = list(optimizer_parameter_shards(chain, module_parameter_names([model]), is_unique))
    assert len(shards) == 1
    assert flags == [True, True]


def test_zero_and_nonfinite_moments_remain_visible():
    zero = tensor_moments(torch.zeros(3), chunk_size=1)
    assert zero.tolist() == [3, 0, 0, 0, 0]
    nonfinite = tensor_moments(torch.tensor([float("inf"), float("nan")]))
    assert torch.isnan(nonfinite[1]) and torch.isnan(nonfinite[4])


@pytest.mark.parametrize(
    "shared,tp_sharded,tp_rank,etp_rank,dp_rank,expert,sharded,expected",
    [
        (True, True, 0, 0, 0, False, True, False),
        (False, False, 1, 0, 0, False, True, False),
        (False, True, 1, 0, 0, False, True, True),
        (False, False, 0, 0, 1, False, False, False),
        (False, False, 1, 0, 0, True, False, True),
        (False, False, 0, 1, 0, True, True, False),
    ],
)
def test_megatron_unique_parameter_filters_parallel_replicas(
    monkeypatch,
    shared,
    tp_sharded,
    tp_rank,
    etp_rank,
    dp_rank,
    expert,
    sharded,
    expected,
):
    pytest.importorskip("megatron.core")
    from megatron.core import parallel_state as mpu

    from verl.utils.megatron.parameter_metrics import megatron_unique_parameter

    parameter = nn.Parameter(torch.ones(2))
    parameter.shared = shared
    parameter.tensor_model_parallel = tp_sharded
    parameter.allreduce = not expert
    tp = SimpleNamespace(rank=lambda: tp_rank)
    etp = SimpleNamespace(rank=lambda: etp_rank)
    dp = object()
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: tp)
    monkeypatch.setattr(mpu, "get_expert_tensor_parallel_group", lambda: etp)
    monkeypatch.setattr(mpu, "get_data_parallel_group", lambda **kwargs: dp)
    monkeypatch.setattr(mpu, "get_expert_data_parallel_group", lambda: dp)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: dp_rank)
    assert megatron_unique_parameter(parameter, sharded) == expected
