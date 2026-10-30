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

"""Module selection, activation lifetime, and checkpoint-safe hidden diagnostics."""

import gc
import math
import weakref

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from verl.utils.megatron.hidden_state_metrics import HiddenStateMetricsCollector


class _TupleOutput(nn.Module):
    def forward(self, tensor):
        return tensor * 2, torch.full((2,), 9999.0)


def test_only_selected_primary_outputs_are_recorded_and_no_activations_survive():
    model = nn.Module()
    model.attention = _TupleOutput()
    model.mlp = _TupleOutput()
    collector = HiddenStateMetricsCollector([model], include=["mlp"], chunk_size=2)
    with collector:
        assert not model.attention._forward_hooks
        with collector.observe_forward():
            model.attention(torch.full((3,), 999.0))
            output, bias = model.mlp(torch.tensor([-1.0, 2.0, 3.0], requires_grad=True))
        reference = weakref.ref(output)
        del output, bias
        gc.collect()
        assert reference() is None
        moments = collector.statistics["hidden_state"]["mlp"]
        assert moments.numel() == 5
        assert not moments.requires_grad and moments.grad_fn is None
    assert not model.mlp._forward_hooks
    metrics = collector.finish()
    expected = dict(mean=8 / 3, absmax=6, mean_abs=4, rms=math.sqrt(56 / 3), l1=12, l2=math.sqrt(56))
    assert {key: value[0] for key, value in metrics.items()} == pytest.approx(
        {f"hidden_state_{name}/mlp": value for name, value in expected.items()}
    )


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_checkpoint_recomputation_does_not_duplicate_activation_metrics_or_change_gradients(use_reentrant):
    model = nn.Sequential(nn.Linear(2, 3), nn.Sigmoid())
    calls = []
    count_handle = model[0].register_forward_hook(lambda *args: calls.append(None))
    value = torch.tensor([[1.0, -2.0]], requires_grad=True)
    collector = HiddenStateMetricsCollector([model], include=["0"])

    def forward_step():
        return checkpoint(model, value, use_reentrant=use_reentrant)

    with collector:
        output = collector.wrap_forward_step(forward_step)()
        output.sum().backward()
    count_handle.remove()
    assert len(calls) == 2
    assert collector.statistics["hidden_state"]["0"][0] == 3
    expected_grad = value.grad.clone()
    value.grad = None
    model(value).sum().backward()
    torch.testing.assert_close(value.grad, expected_grad, rtol=0, atol=0)


def test_microbatches_are_weighted_by_element_count_and_noncontiguous_outputs_work():
    model = nn.Identity()
    collector = HiddenStateMetricsCollector([model], include=["model"], chunk_size=2)
    with collector, collector.observe_forward():
        model(torch.tensor([[1.0, 2.0], [3.0, 4.0]]).t())
        model(torch.tensor([10.0]))
    metrics = collector.finish()
    assert metrics["hidden_state_mean/model"] == [4]
    assert metrics["hidden_state_l1/model"] == [20]
    assert metrics["hidden_state_rms/model"][0] == pytest.approx(math.sqrt(130 / 5))


def test_forward_exception_removes_hooks_and_resets_recording():
    model = nn.Identity()
    collector = HiddenStateMetricsCollector([model], include=["model"])
    with pytest.raises(RuntimeError, match="forward failed"), collector:
        with collector.observe_forward():
            model(torch.ones(2))
            raise RuntimeError("forward failed")
    assert not model._forward_hooks
    assert not collector.handles
    assert not collector.active
    assert collector.finish() == {}


def test_empty_selection_registers_no_hooks():
    model = nn.Linear(2, 1)
    collector = HiddenStateMetricsCollector([model], include=[])
    with collector, collector.observe_forward():
        model(torch.ones(2))
        assert not model._forward_hooks
    assert collector.finish() == {}


def test_hidden_moments_merge_across_pipeline_stages(monkeypatch):
    import verl.utils.megatron.parameter_metrics as module

    collector = HiddenStateMetricsCollector([nn.Identity()], include=["model"])
    with collector, collector.observe_forward():
        collector.modules[0](torch.tensor([1.0, 3.0]))
    monkeypatch.setattr(module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(module.dist, "get_world_size", lambda: 2)

    def gather(names, local):
        names[:] = [local, ["remote"]]

    def reduce(tensor, op):
        if op == module.dist.ReduceOp.SUM:
            tensor[1, 0] += torch.tensor([1, 5, 5, 25], dtype=torch.float64)
        else:
            tensor[1, 0] = 5

    monkeypatch.setattr(module.dist, "all_gather_object", gather)
    monkeypatch.setattr(module.dist, "all_reduce", reduce)
    metrics = collector.finish()
    assert metrics["hidden_state_mean/model"] == [2]
    assert metrics["hidden_state_mean/remote"] == [5]
    assert metrics["hidden_state_l2/remote"] == [5]
