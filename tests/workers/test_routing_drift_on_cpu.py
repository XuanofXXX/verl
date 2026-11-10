# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Unit tests for the route drift metric comparison logic.

Tests ``RouterReplay._record_drift`` and the static aggregation methods
(``get_global_drift_stats``, ``clear_global_drift_stats``) plus the
ratio computation in ``format_drift_metrics``, including the π_old↔π_new
policy-drift component (``native_baseline_idx``).

Pure CPU / pure PyTorch — no Megatron or GPU required.
"""

import pytest
import torch

from verl.utils.megatron import router_replay_utils as rr_utils
from verl.utils.megatron.router_metrics import RouterMetricsAccumulator, format_router_metrics
from verl.utils.megatron.router_replay_patch import (
    RouterReplay,
    RouterReplayAction,
    _patched_topk_routing_with_score_function,
    suspend_routing_observation,
)
from verl.utils.megatron.router_replay_utils import format_drift_metrics


@pytest.fixture(autouse=True)
def clean_router_instances():
    """Clear the global router_instances list before and after each test."""
    RouterReplay.router_instances.clear()
    yield
    RouterReplay.router_instances.clear()


def _make_router():
    """Create a fresh RouterReplay instance (auto-appended to router_instances)."""
    return RouterReplay()


def _ratios(stats: dict) -> dict:
    """Run format_drift_metrics and unwrap its single-element metric lists."""
    return {key: values[0] for key, values in format_drift_metrics(stats).items()}


class TestRecordDrift:
    """Tests for the per-instance _record_drift comparison logic."""

    def test_identical_routing(self):
        """Same expert set → exact_match=1.0, overlap=1.0, ratio=1.0."""
        router = _make_router()
        topk, num_experts = 4, 8
        # [2 tokens, topk=4]
        vllm_idx = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
        native_idx = vllm_idx.clone()
        scores = torch.rand(2, num_experts)

        router._record_drift(vllm_idx, native_idx, scores)

        stats = router.get_drift_stats()
        assert stats["total"] == 2
        assert stats["exact_match"] == 2
        assert stats["overlap_sum"] == 2 * topk  # 8
        assert stats["topk_regret_sum"] == pytest.approx(0.0)
        assert stats["mismatch_tokens"] == 0
        assert stats["topk"] == topk

    def test_different_order_same_set(self):
        """Different order, same expert set → exact match (order-invariant)."""
        router = _make_router()
        vllm_idx = torch.tensor([[0, 1, 2, 3]])
        native_idx = torch.tensor([[3, 2, 1, 0]])  # reversed
        scores = torch.rand(1, 8)

        router._record_drift(vllm_idx, native_idx, scores)

        stats = router.get_drift_stats()
        assert stats["exact_match"] == 1  # order-invariant
        assert stats["overlap_sum"] == 4

    def test_partial_overlap(self):
        """topk=8, 6 of 8 overlap → exact_match=0, overlap=0.75."""
        router = _make_router()
        topk = 8
        # vLLM: experts 0-7, native: experts 2-9 → overlap = {2,3,4,5,6,7} = 6
        vllm_idx = torch.tensor([list(range(0, topk))])
        native_idx = torch.tensor([list(range(2, 2 + topk))])
        scores = torch.rand(1, 16)

        router._record_drift(vllm_idx, native_idx, scores)

        stats = router.get_drift_stats()
        assert stats["exact_match"] == 0
        assert stats["overlap_sum"] == 6.0

        ratios = _ratios(stats)
        assert ratios["routing_drift/overlap_ratio"] == pytest.approx(6.0 / 8.0)

    def test_completely_different(self):
        """Disjoint expert sets → exact_match=0, overlap=0."""
        router = _make_router()
        vllm_idx = torch.tensor([[0, 1, 2, 3]])
        native_idx = torch.tensor([[4, 5, 6, 7]])
        scores = torch.rand(1, 8)

        router._record_drift(vllm_idx, native_idx, scores)

        stats = router.get_drift_stats()
        assert stats["exact_match"] == 0
        assert stats["overlap_sum"] == 0.0

    def test_actor_topk_regret_uses_pre_softmax_logits(self):
        """The regret is the mean logit gap over swapped experts."""
        router = _make_router()
        # Actor logits: token 0 → [4.0, 1.0, 0.0, -1.0]
        logits = torch.tensor([[4.0, 1.0, 0.0, -1.0]])
        # vLLM picks experts [1, 2] (suboptimal), native picks [0, 1] (optimal)
        vllm_idx = torch.tensor([[1, 2]])
        native_idx = torch.tensor([[0, 1]])

        router._record_drift(vllm_idx, native_idx, logits)

        stats = router.get_drift_stats()
        # A={2}, B={0}; regret=z_pi[0]-z_pi[2]=4.0.
        assert stats["topk_regret_sum"] == pytest.approx(4.0)
        assert stats["mismatch_tokens"] == 1

        ratios = _ratios(stats)
        assert ratios["routing_drift/topk_regret"] == pytest.approx(4.0)
        assert ratios["routing_drift/topk_regret_mean"] == pytest.approx(4.0)
        assert ratios["routing_drift/topk_regret_std"] == pytest.approx(0.0)
        assert ratios["routing_drift/topk_regret_absmax"] == pytest.approx(4.0)
        assert ratios["routing_drift/topk_regret_max"] == pytest.approx(4.0)

    def test_regret_nonfinite_logit_gap_is_neutral(self):
        """REIS must not propagate an ``inf - inf`` router-logit gap."""
        regret = torch.tensor([0.5, float("inf"), float("nan")])

        sanitized = RouterReplay.finite_regret_or_zero(regret)

        assert torch.equal(sanitized, torch.tensor([0.5, 0.0, 0.0]))

    def test_disabling_regret_collection_does_not_discard_forward_values(self):
        """The engine may disable collection before backward recomputation.

        The already-collected original-forward regret must remain available for
        the loss callback; only subsequent router calls are prevented from
        appending stale tensors.
        """
        router = _make_router()
        router._token_regret_calls.append(torch.tensor([1.0, 2.0]))

        RouterReplay.set_regret_collection_enabled(False)

        assert not router.regret_collection_enabled
        assert torch.equal(RouterReplay.pop_cross_layer_token_regret(), torch.tensor([1.0, 2.0]))

    def test_multiple_tokens_mixed(self):
        """Mix of exact and partial matches across tokens."""
        router = _make_router()
        topk = 4
        # token 0: identical, token 1: 2 overlap, token 2: 0 overlap
        vllm_idx = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]])
        native_idx = torch.tensor([[0, 1, 2, 3], [2, 3, 4, 5], [4, 5, 6, 7]])
        scores = torch.rand(3, 8)

        router._record_drift(vllm_idx, native_idx, scores)

        stats = router.get_drift_stats()
        assert stats["total"] == 3
        assert stats["exact_match"] == 1  # only token 0
        assert stats["overlap_sum"] == 4 + 2 + 0  # 6

        ratios = _ratios(stats)
        assert ratios["routing_drift/exact_match_acc"] == pytest.approx(1.0 / 3.0)
        assert ratios["routing_drift/overlap_ratio"] == pytest.approx(6.0 / (3 * topk))


class TestGlobalAggregation:
    """Tests for static methods: get_global_drift_stats, clear_global_drift_stats."""

    def test_multi_layer_aggregation(self):
        """Two router instances (layers) aggregate correctly."""
        r1 = _make_router()
        r2 = _make_router()
        scores = torch.rand(2, 8)
        vllm = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
        native_same = vllm.clone()
        native_diff = torch.tensor([[4, 5, 6, 7], [4, 5, 6, 7]])

        r1._record_drift(vllm, native_same, scores)
        r2._record_drift(vllm, native_diff, scores)

        stats = RouterReplay.get_global_drift_stats()
        assert stats["total"] == 4  # 2 tokens × 2 layers
        assert stats["exact_match"] == 2  # only r1's 2 tokens
        assert stats["overlap_sum"] == 8.0 + 0.0  # r1: 8, r2: 0

    def test_clear_resets_accumulators(self):
        """clear_global_drift_stats resets all instances."""
        router = _make_router()
        router._record_drift(torch.tensor([[0, 1]]), torch.tensor([[0, 1]]), torch.rand(1, 4))
        assert router._drift.total > 0

        RouterReplay.clear_global_drift_stats()
        assert router._drift.total == 0
        assert router._drift.exact_match == 0

    def test_get_does_not_reset(self):
        """get_global_drift_stats does NOT clear (caller must call clear separately)."""
        router = _make_router()
        router._record_drift(torch.tensor([[0, 1]]), torch.tensor([[0, 1]]), torch.rand(1, 4))
        stats1 = RouterReplay.get_global_drift_stats()
        stats2 = RouterReplay.get_global_drift_stats()
        assert stats1 == stats2  # not cleared between calls

    def test_first_mismatch_layer_uses_earliest_layer_per_token(self):
        """First Mismatch Layer is the lowest mismatched MoE layer per token."""
        first_layer = _make_router()
        second_layer = _make_router()
        first_layer.set_drift_layer_idx(3)
        second_layer.set_drift_layer_idx(7)
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0], [3.0, 2.0, 1.0, 0.0]])

        # Token 0 first mismatches at layer 3; token 1 only at layer 7.
        first_layer._record_drift(torch.tensor([[2, 3], [0, 1]]), torch.tensor([[0, 1], [0, 1]]), logits)
        second_layer._record_drift(torch.tensor([[2, 3], [2, 3]]), torch.tensor([[0, 1], [0, 1]]), logits)

        stats = RouterReplay.get_global_drift_stats()
        assert stats["first_mismatch_tokens"] == 2
        assert stats["first_mismatch_layer_sum"] == 3 + 7
        ratios = _ratios(stats)
        assert "routing_drift/first_mismatch_layer" not in ratios
        # Per-layer counts are emitted as a first-mismatch distribution.
        policy = format_drift_metrics(stats, prefix="routing_drift/policy")
        assert policy["policy_first_mismatch_layer/layer_03_ratio"] == [0.5]
        assert all(key.count("/") == 1 for key in policy)
        assert ratios["first_mismatch_layer/layer_03_ratio"] == pytest.approx(0.5)
        assert ratios["first_mismatch_layer/layer_07_ratio"] == pytest.approx(0.5)
        # Ties break toward the first layer seen; assert mode belongs to the set.
        assert ratios["routing_drift/first_mismatch_layer_mode"] in (3.0, 7.0)
        assert ratios["routing_drift/first_mismatch_layer_mode_ratio"] == pytest.approx(0.5)
        # A clear winner: layer 7 dominates, so mode is 7 even though the
        # mean (5.0) sits on a layer no token ever mismatched on first.
        # (Pretend 4 tokens mismatched: 1 first at layer 3, 3 first at 7.)
        stats["first_mismatch_layer_counts"] = {3: 1, 7: 3}
        stats["first_mismatch_tokens"] = 4
        ratios = _ratios(stats)
        assert ratios["routing_drift/first_mismatch_layer_mode"] == 7.0
        assert ratios["routing_drift/first_mismatch_layer_mode_ratio"] == pytest.approx(0.75)

    def test_per_layer_mismatch_ratios_are_emitted(self):
        """Each MoE layer emits its own mismatch frequency."""
        matching_layer = _make_router()
        mismatching_layer = _make_router()
        matching_layer.set_drift_layer_idx(3)
        mismatching_layer.set_drift_layer_idx(7)
        logits = torch.rand(2, 4)
        rollout = torch.tensor([[0, 1], [2, 3]])

        matching_layer._record_drift(rollout, rollout.clone(), logits)
        mismatching_layer._record_drift(rollout, torch.tensor([[2, 3], [0, 1]]), logits)

        stats = RouterReplay.get_global_drift_stats()
        assert stats["per_layer"][3]["mismatch_tokens"] == 0
        assert stats["per_layer"][7]["mismatch_tokens"] == 2

        ratios = _ratios(stats)
        assert ratios["mismatch_ratio_per_layer/layer_03"] == pytest.approx(0.0)
        assert ratios["mismatch_ratio_per_layer/layer_07"] == pytest.approx(1.0)
        assert ratios["overlap_ratio_per_layer/layer_03"] == pytest.approx(1.0)
        assert ratios["overlap_ratio_per_layer/layer_07"] == pytest.approx(0.0)
        policy_metrics = format_drift_metrics(stats, prefix="routing_drift/policy")
        assert policy_metrics["policy_mismatch_ratio_per_layer/layer_07"] == [1.0]
        assert policy_metrics["policy_overlap_ratio_per_layer/layer_03"] == [1.0]
        assert all(key.count("/") == 1 for key in policy_metrics)
        assert "routing_drift/layer_7_mismatch_ratio" not in ratios


class TestPolicyDrift:
    """Tests for the π_old↔π_new policy-drift component (native_baseline_idx)."""

    def test_baseline_splits_total_into_policy_and_numeric(self):
        """With a π_old baseline, aggregate and policy drift accumulate separately.

        vLLM routed [[0, 1]]; π_old native (baseline) routed [[0, 1]] (identical
        to vLLM — pure numerics); π_new native routes [[2, 3]]. Aggregate drift
        must mismatch, policy drift must mismatch, while the numeric-only
        component (vLLM vs baseline) would have matched.
        """
        router = _make_router()
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        vllm_idx = torch.tensor([[0, 1]])
        native_old = torch.tensor([[0, 1]])
        native_new = torch.tensor([[2, 3]])

        router._record_drift(vllm_idx, native_new, logits, baseline_indices=native_old)

        # Aggregate: vLLM vs π_new native → mismatch.
        stats = RouterReplay.get_global_drift_stats()
        assert stats["total"] == 1
        assert stats["exact_match"] == 0
        # Policy: π_old native vs π_new native → mismatch.
        policy = RouterReplay.get_global_policy_drift_stats()
        assert policy["total"] == 1
        assert policy["exact_match"] == 0

    def test_policy_drift_matches_when_routing_frozen(self):
        """Identical π_old/π_new native routing → policy drift is a perfect match."""
        router = _make_router()
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
        vllm_idx = torch.tensor([[2, 3]])  # vLLM disagrees — aggregate drift only
        native_idx = torch.tensor([[0, 1]])

        router._record_drift(vllm_idx, native_idx, logits, baseline_indices=native_idx.clone())

        stats = RouterReplay.get_global_drift_stats()
        assert stats["exact_match"] == 0
        policy = RouterReplay.get_global_policy_drift_stats()
        assert policy["exact_match"] == 1
        assert policy["mismatch_tokens"] == 0

    def test_no_baseline_means_no_policy_stats(self):
        """Without a baseline (old-logprob pass, bypass mode) only aggregate drift exists."""
        router = _make_router()
        router._record_drift(torch.tensor([[0, 1]]), torch.tensor([[2, 3]]), torch.rand(1, 4))

        assert RouterReplay.get_global_policy_drift_stats()["total"] == 0

    def test_baseline_rows_slices_valid_rows(self):
        """baseline_rows aligns the full micro-batch baseline to the rollout-valid rows."""
        router = _make_router()
        router.set_native_baseline_indices(torch.tensor([[0, 1], [2, 3], [4, 5]]))

        rows = router.baseline_rows(torch.tensor([True, False, True]))

        assert torch.equal(rows, torch.tensor([[0, 1], [4, 5]]))

    def test_incompatible_baseline_shape_is_skipped(self):
        """A baseline with a different token layout must not crash or record."""
        router = _make_router()
        router._record_drift(
            torch.tensor([[0, 1]]),
            torch.tensor([[2, 3]]),
            torch.rand(1, 4),
            baseline_indices=torch.tensor([[0, 1], [2, 3]]),  # 2 tokens vs 1
        )

        assert RouterReplay.get_global_policy_drift_stats()["total"] == 0
        assert RouterReplay.get_global_drift_stats()["total"] == 1

    def test_clear_indices_resets_baseline(self):
        router = _make_router()
        router.set_native_baseline_indices(torch.tensor([[0, 1]]))
        router.clear_indices()
        assert router.native_baseline_idx is None


@pytest.mark.parametrize("score_function", ["softmax", "sigmoid"])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("action", [RouterReplayAction.REPLAY_FORWARD, RouterReplayAction.OBSERVE])
def test_router_logit_metrics_follow_replay_mask_and_skip_recomputation(score_function, enabled, action):
    router = _make_router()
    router.set_drift_layer_idx(0)
    router.set_router_replay_action(action)
    router.drift_metric_enabled = enabled
    router.set_target_indices(
        torch.tensor([[2, 3], [-1, -1], [0, 1], [1, 2]]),
        replay_mask=torch.tensor([False, True, True, True]),
    )
    logits = torch.tensor([[300, 200, 100, 0], [300, 200, 100, 0], [6, 4, 2, 0], [12, 8, 4, 0]]).float()

    def forward():
        return _patched_topk_routing_with_score_function(
            logits,
            topk=2,
            use_pre_softmax=False,
            num_groups=1,
            group_topk=None,
            score_function=score_function,
            expert_bias=None,
            fused=False,
            router_replay=router,
            scaling_factor=1.0,
        )

    forward()
    if not enabled:
        assert router._router_metrics.state is None
        return
    state = RouterReplay.get_global_router_stats(1, device="cpu", dtype=torch.float64)
    metrics = format_router_metrics(state)
    assert router._drift.total == 2  # masked and sentinel rows do not enter any new metric
    assert metrics["router/margin_p50"][0] == pytest.approx(2, rel=0.023)
    assert metrics["router_margin_p50_per_layer/layer_00"] == metrics["router/margin_p50"]
    scores = logits[-1].softmax(-1) if score_function == "softmax" else logits[-1].sigmoid()
    regret = 1 - scores[[1, 2]].sum() / scores[[0, 1]].sum()
    assert metrics["routing_drift/gate_mass_regret_mean"][0] == pytest.approx(regret.item() / 2, abs=1e-7)
    if action == RouterReplayAction.OBSERVE:
        with suspend_routing_observation():
            forward()
    else:
        router.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)
        forward()
    torch.testing.assert_close(state, RouterReplay.get_global_router_stats(1, device="cpu", dtype=torch.float64))
    RouterReplay.clear_global_drift_stats()
    assert router._router_metrics.state is None


@pytest.mark.parametrize("reduce_over", ["mp", "dp_cp"])
@pytest.mark.parametrize("local_tokens", [0, 1])
def test_router_histograms_reduce_across_parallel_token_shards(monkeypatch, reduce_over, local_tokens):
    from types import SimpleNamespace

    mp_group, dp_group = object(), object()
    monkeypatch.setattr(rr_utils, "device_name", "cpu")
    monkeypatch.setattr(rr_utils.mpu, "get_model_parallel_group", lambda: mp_group)

    def get_dp_group(*, with_context_parallel):
        assert with_context_parallel
        return dp_group

    monkeypatch.setattr(rr_utils.mpu, "get_data_parallel_group", get_dp_group)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    target_group = mp_group if reduce_over == "mp" else dp_group
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2 if group is target_group else 1)
    router = _make_router()
    router.set_drift_layer_idx(0)
    if local_tokens:
        router._record_drift(torch.tensor([[2, 3]]), torch.tensor([[0, 1]]), torch.tensor([[3.0, 2.0, 1.0, 0.0]]))
    remote = RouterMetricsAccumulator()
    logits = torch.tensor([[300.0, 200.0, 100.0, 0.0]]).expand(99, -1)
    indices = logits.topk(2, dim=-1).indices
    remote.record(logits, indices, indices)
    remote_state = RouterMetricsAccumulator.empty_state(1, device="cpu", dtype=torch.float64)
    remote_state[0] = remote.state
    remote_state[1] = remote.state
    merges = []

    def all_reduce(tensor, op, group):
        if tensor.shape == remote_state.shape:
            assert group is target_group
            merges.append(group)
            tensor.add_(remote_state)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    result = rr_utils.gather_and_clear_drift_stats(SimpleNamespace(num_layers=1))
    metrics = result["router_metrics"]
    assert merges == [target_group]
    assert metrics["router/margin_p50"][0] == pytest.approx(100, rel=0.023)
    expected = local_tokens * (1 - torch.exp(torch.tensor(-2.0)).item()) / (99 + local_tokens)
    assert metrics["routing_drift/gate_mass_regret_mean"][0] == pytest.approx(expected)
    assert router._router_metrics.state is None


class TestFormatDriftMetrics:
    """Tests for the ratio computation in format_drift_metrics."""

    def test_prefix_parameter(self):
        """The policy component is emitted under routing_drift_policy/*."""
        stats = {
            "total": 10,
            "exact_match": 5,
            "overlap_sum": 30.0,
            "topk_regret_sum": 0.0,
            "topk_regret_sq_sum": 0.0,
            "topk_regret_absmax": 0.0,
            "topk_regret_max": 0.0,
            "topk_regret_min": 0.0,
            "mismatch_tokens": 5,
            "topk": 4,
        }
        metrics = format_drift_metrics(stats, prefix="routing_drift/policy")
        assert set(metrics) == {
            "routing_drift_policy/exact_match_acc",
            "routing_drift_policy/overlap_ratio",
            "routing_drift_policy/topk_regret",
            "routing_drift_policy/topk_regret_mean",
            "routing_drift_policy/topk_regret_std",
            "routing_drift_policy/topk_regret_absmax",
            "routing_drift_policy/topk_regret_max",
        }
        assert metrics["routing_drift_policy/exact_match_acc"] == [0.5]

    def test_perfect_agreement(self):
        """All exact matches have no TopK-Regret metric."""
        stats = {
            "total": 100,
            "exact_match": 100,
            "overlap_sum": 800.0,  # 100 tokens × topk=8
            "topk_regret_sum": 0.0,
            "topk_regret_sq_sum": 0.0,
            "topk_regret_absmax": 0.0,
            "topk_regret_max": 0.0,
            "topk_regret_min": 0.0,
            "mismatch_tokens": 0,
            "topk": 8,
        }
        ratios = _ratios(stats)
        assert ratios["routing_drift/exact_match_acc"] == pytest.approx(1.0)
        assert ratios["routing_drift/overlap_ratio"] == pytest.approx(1.0)
        assert "routing_drift/topk_regret" not in ratios

    def test_no_raw_counter_keys_are_emitted(self):
        """Only aggregated routing_drift/* ratios are emitted — no raw counters."""
        stats = {
            "total": 10,
            "exact_match": 8,
            "overlap_sum": 36.0,
            "topk_regret_sum": 3.0,
            "topk_regret_sq_sum": 5.0,
            "topk_regret_absmax": 2.0,
            "topk_regret_max": 2.0,
            "topk_regret_min": 1.0,
            "mismatch_tokens": 2,
            "topk": 4,
        }
        metrics = format_drift_metrics(stats)
        assert all(not key.startswith("routing_drift_raw") for key in metrics)
        # Values are single-element lists, matching other per-micro-batch metrics.
        assert all(isinstance(v, list) and len(v) == 1 for v in metrics.values())
        ratios = {key: values[0] for key, values in metrics.items()}
        assert ratios["routing_drift/exact_match_acc"] == pytest.approx(0.8)
        assert ratios["routing_drift/overlap_ratio"] == pytest.approx(0.9)
        assert ratios["routing_drift/topk_regret"] == pytest.approx(1.5)

    def test_zero_mismatches_omits_topk_regret(self):
        """No mismatch means the conditional TopK-Regret is omitted."""
        stats = {
            "total": 10,
            "exact_match": 0,
            "overlap_sum": 0.0,
            "topk_regret_sum": 0.0,
            "topk_regret_sq_sum": 0.0,
            "topk_regret_absmax": 0.0,
            "topk_regret_max": 0.0,
            "topk_regret_min": 0.0,
            "mismatch_tokens": 0,
            "topk": 4,
        }
        ratios = _ratios(stats)
        assert "routing_drift/topk_regret" not in ratios
        assert ratios["routing_drift/exact_match_acc"] == 0.0
        assert ratios["routing_drift/overlap_ratio"] == 0.0
