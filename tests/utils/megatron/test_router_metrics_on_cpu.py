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

"""Numerical and merge semantics for bounded-memory router diagnostics."""

import pytest
import torch

from verl.utils.megatron.router_metrics import RouterMetricsAccumulator, format_router_metrics


def _record(logits, rollout=None, topk=2, score_function="softmax"):
    native = logits.topk(topk, dim=-1).indices
    accumulator = RouterMetricsAccumulator()
    accumulator.record(logits, native if rollout is None else rollout, native, score_function)
    return accumulator


def _metrics(accumulator):
    return {key: value[0] for key, value in format_router_metrics(accumulator.state.unsqueeze(0)).items()}


def test_boundary_margin_and_normalization_are_shift_invariant():
    logits = torch.tensor([[6.0, 4.0, 2.0, 0.0]])
    metrics = _metrics(_record(logits))
    assert metrics["router/logits_std_mean"] == pytest.approx(20**0.5 / 2)
    for percentile in (1, 5, 50):
        assert metrics[f"router/margin_p{percentile}"] == pytest.approx(2, rel=0.023)
        assert metrics[f"router/margin_rel_p{percentile}"] == pytest.approx(2 / logits.std(correction=0), rel=0.023)
    shifted = _metrics(_record(logits + 1000))
    scaled = _metrics(_record(logits * 16))
    assert shifted == metrics
    for percentile in (1, 5, 50):
        assert scaled[f"router/margin_rel_p{percentile}"] == metrics[f"router/margin_rel_p{percentile}"]
        assert scaled[f"router/margin_p{percentile}"] == pytest.approx(16 * metrics[f"router/margin_p{percentile}"])


@pytest.mark.parametrize("score_function", ["softmax", "sigmoid"])
def test_gate_mass_regret_matches_probability_ratio(score_function):
    logits = torch.tensor([[6.0, 4.0, 2.0, 0.0], [6.0, 4.0, 2.0, 0.0]])
    rollout = torch.tensor([[0, 1], [1, 2]])
    metrics = _metrics(_record(logits, rollout, score_function=score_function))
    scores = logits.double().softmax(-1) if score_function == "softmax" else logits.double().sigmoid()
    expected = (1 - scores[1, [1, 2]].sum() / scores[1, [0, 1]].sum()).item()
    assert metrics["routing_drift/gate_mass_regret_mean"] == pytest.approx(expected / 2, abs=1e-7)
    assert metrics["routing_drift/gate_mass_regret_mismatch_mean"] == pytest.approx(expected, abs=1e-7)


def test_mass_regret_uses_scores_before_selected_set_renormalization():
    # Both post-top-k sets normalize to mass one, which would erase this loss.
    logits = torch.tensor([[1002.0, 1000.0, 998.0, 996.0]])
    rollout = torch.tensor([[2, 3]])
    metrics = _metrics(_record(logits, rollout))
    assert metrics["routing_drift/gate_mass_regret_mean"] == pytest.approx(1 - torch.exp(torch.tensor(-4.0)))
    assert _metrics(_record(logits - 1000, rollout)) == metrics


def test_reordered_sets_and_tied_logits_have_exactly_zero_regret():
    metrics = _metrics(_record(torch.zeros(3, 4), torch.tensor([[1, 0], [2, 3], [0, 1]])))
    assert metrics["routing_drift/gate_mass_regret_mean"] == 0
    assert metrics["routing_drift/gate_mass_regret_mismatch_mean"] == 0
    assert metrics["router/logits_std_mean"] == 0
    for name in ("margin", "margin_rel"):
        for percentile in (1, 5, 50):
            assert metrics[f"router/{name}_p{percentile}"] == 0


def test_histograms_merge_tokens_instead_of_averaging_quantiles():
    low = _record(torch.tensor([[3.0, 2.0, 1.0, 0.0]]))
    high = _record(torch.tensor([[300.0, 200.0, 100.0, 0.0]]).expand(99, -1))
    merged = RouterMetricsAccumulator.empty_state(2, device="cpu", dtype=torch.float64)
    merged[0] = low.state + high.state
    merged[1] = low.state
    merged[2] = high.state
    metrics = {key: value[0] for key, value in format_router_metrics(merged).items()}
    assert metrics["router/margin_p1"] == pytest.approx(1, rel=0.023)
    assert metrics["router/margin_p5"] == pytest.approx(100, rel=0.023)
    assert metrics["router/margin_p50"] == pytest.approx(100, rel=0.023)
    assert metrics["router_margin_p50_per_layer/layer_00"] == pytest.approx(1, rel=0.023)
    assert metrics["router_margin_p50_per_layer/layer_01"] == pytest.approx(100, rel=0.023)

    sequential = RouterMetricsAccumulator()
    for logits in (torch.tensor([[3.0, 2.0, 1.0, 0.0]]), torch.tensor([[300.0, 200.0, 100.0, 0.0]]).expand(99, -1)):
        native = logits.topk(2, dim=-1).indices
        sequential.record(logits, native, native)
    torch.testing.assert_close(sequential.state, merged[0])


def test_invalid_logits_do_not_poison_finite_percentiles():
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0], [float("nan"), 2, 1, 0], [float("inf"), 2, 1, 0]])
    metrics = _metrics(_record(logits))
    assert metrics["router/nonfinite_logits_ratio"] == pytest.approx(2 / 3)
    assert metrics["router/margin_p50"] == pytest.approx(1, rel=0.023)
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


def test_no_boundary_when_all_experts_are_selected_and_empty_state_is_omitted():
    metrics = _metrics(_record(torch.zeros(2, 2)))
    assert not any("margin" in key for key in metrics)
    assert metrics["routing_drift/gate_mass_regret_mean"] == 0
    assert format_router_metrics(RouterMetricsAccumulator.empty_state(2, device="cpu", dtype=torch.float64)) == {}


def test_collection_is_detached_and_reset_releases_state():
    accumulator = _record(torch.randn(3, 4, requires_grad=True))
    assert not accumulator.state.requires_grad
    accumulator.reset()
    assert accumulator.state is None
