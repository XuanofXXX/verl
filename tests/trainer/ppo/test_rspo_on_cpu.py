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

"""CPU tests for Router-Shift Policy Optimization (arXiv:2510.23027)."""

import pytest
import torch

from verl.trainer.ppo.core_algos import (
    compute_policy_loss_geo_mean,
    compute_policy_loss_gspo,
    compute_policy_loss_vanilla,
)
from verl.utils.megatron.router_replay_patch import (
    RouterReplay,
    RouterReplayAction,
    _patched_topk_routing_with_score_function,
    _router_probs_on_indices,
    compute_rspo_weights,
)
from verl.workers.config import ActorConfig, EngineRouterReplayConfig


@pytest.fixture(autouse=True)
def _clean_router_instances():
    saved = RouterReplay.router_instances
    RouterReplay.router_instances = []
    yield
    RouterReplay.router_instances = saved


def _actor_config() -> ActorConfig:
    return ActorConfig(strategy="megatron", rollout_n=1, ppo_micro_batch_size_per_gpu=1)


def _route(router, logits):
    return _patched_topk_routing_with_score_function(
        logits,
        topk=2,
        use_pre_softmax=False,
        num_groups=None,
        group_topk=None,
        score_function="softmax",
        expert_bias=None,
        fused=False,
        router_replay=router,
        scaling_factor=None,
    )


@pytest.mark.parametrize(
    "action", [RouterReplayAction.OBSERVE, RouterReplayAction.REPLAY_FORWARD, RouterReplayAction.RECORD]
)
@pytest.mark.parametrize("logging_only", [False, True])
def test_policy_shift_uses_frozen_megatron_old_experts_without_drift_metrics(action, logging_only):
    router = RouterReplay()
    router.router_replay_action = action
    router.rspo_mode = not logging_only
    router.pinew_piold_mode = logging_only
    router.drift_metric_enabled = False
    router.native_baseline_capture_enabled = True
    router.old_probs_collection_enabled = True
    old = torch.tensor([[4.0, 3.0, 1.0, 0.0, -2.0, -3.0], [4.0, 3.0, 1.0, 0.0, -2.0, -3.0]])
    new = torch.tensor([[0.0, 1.0, 4.0, 3.0, -1.0, -2.0], [0.0, 1.0, 4.0, 3.0, -1.0, -2.0]])
    rollout = torch.tensor([[4, 5], [-1, -1]])
    if action != RouterReplayAction.RECORD:
        router.set_target_indices(rollout, replay_mask=torch.tensor([True, False]))
    _route(router, old)
    baseline = router.recorded_topk_idx.clone()
    reference = router.recorded_topk_probs.clone()
    torch.testing.assert_close(baseline, old.topk(2).indices)
    torch.testing.assert_close(reference[0], old.softmax(-1)[0, :2])

    router.old_probs_collection_enabled = False
    router.native_baseline_capture_enabled = False
    router.regret_collection_enabled = True
    if action == RouterReplayAction.RECORD:
        router.router_replay_action = RouterReplayAction.REPLAY_FORWARD
        router.set_target_indices(baseline)
    router.set_target_probs(reference)
    router.set_native_baseline_indices(baseline)
    _route(router, old)
    torch.testing.assert_close(router._token_regret_calls.pop(), torch.zeros(2))
    _, actual_routes = _route(router, new)
    signal = router._token_regret_calls.pop()
    expected = (new.log_softmax(-1).gather(1, baseline) - old.log_softmax(-1).gather(1, baseline)).abs().mean(-1)
    if action != RouterReplayAction.RECORD:
        expected[1] = 0
    torch.testing.assert_close(signal, expected)
    rollout_delta = (new.log_softmax(-1)[0, 4:] - old.log_softmax(-1)[0, 4:]).abs().mean()
    assert not torch.isclose(signal[0], rollout_delta)
    # Observation still executes the current native experts; the frozen
    # anchor affects probability evaluation, never the dispatched routes.
    if action == RouterReplayAction.OBSERVE:
        torch.testing.assert_close(
            actual_routes, torch.zeros_like(new, dtype=torch.bool).scatter(1, new.topk(2).indices, True)
        )
    torch.testing.assert_close(router.recorded_topk_probs, reference)
    torch.testing.assert_close(router.native_baseline_idx, baseline)


def test_rspo_missing_old_native_experts_fails_instead_of_using_rollout():
    router = RouterReplay()
    router.router_replay_action = RouterReplayAction.OBSERVE
    router.rspo_mode = True
    router.regret_collection_enabled = True
    router.set_target_indices(torch.tensor([[2, 3]]))
    router.set_target_probs(torch.tensor([[0.4, 0.3]]))
    with pytest.raises(RuntimeError, match="Megatron-old expert indices"):
        _route(router, torch.tensor([[4.0, 3.0, 1.0, 0.0]]))


def test_rspo_config_defaults_and_validation():
    config = EngineRouterReplayConfig(rspo_enabled=True)
    assert config.rspo_gamma_min == 0.8
    with pytest.raises(ValueError, match="mutually exclusive"):
        EngineRouterReplayConfig(rspo_enabled=True, regret_is_enabled=True)
    with pytest.raises(ValueError, match="rspo_gamma_min"):
        EngineRouterReplayConfig(rspo_enabled=True, rspo_gamma_min=0.0)


def test_pinew_piold_drift_config_validation():
    # Logging-only mode shares RSPO's signal, so it may run alongside RSPO...
    config = EngineRouterReplayConfig(pinew_piold_drift_enabled=True, rspo_enabled=True)
    assert config.pinew_piold_drift_enabled
    # ...but not alongside the modes collecting a different signal.
    with pytest.raises(ValueError, match="mutually exclusive"):
        EngineRouterReplayConfig(pinew_piold_drift_enabled=True, regret_is_enabled=True)
    with pytest.raises(ValueError, match="mutually exclusive"):
        EngineRouterReplayConfig(pinew_piold_drift_enabled=True, token_dropout_enabled=True)


def test_pinew_piold_drift_signal_matches_equations_six_and_seven():
    # The drift log reuses RSPO's Eq. (5) signal; the per-token Δ and γ
    # follow Eqs. (6)-(7) exactly as compute_rspo_weights derives them.
    router = RouterReplay()
    old = torch.tensor([[0.4, 0.2], [0.5, 0.25]], requires_grad=True)
    current = torch.tensor([[0.2, 0.1], [0.5, 0.125]], requires_grad=True)
    router.set_target_probs(old)
    signal = router._collect_rspo_signal(current, torch.tensor([True, True]))
    # Two local layers produce the same per-token deviation: stack + sum
    # mirrors pop_cross_layer_token_regret's cross-layer aggregation.
    layer_sum = torch.stack([signal, signal]).sum(dim=0)
    delta, raw_gamma, _ = compute_rspo_weights(layer_sum, num_moe_layers=2, gamma_min=0.8)
    per_layer = torch.log(torch.tensor(2.0))
    torch.testing.assert_close(delta, torch.tensor([per_layer, per_layer / 2.0]))
    torch.testing.assert_close(raw_gamma, torch.exp(-delta))
    assert not delta.requires_grad


def test_router_probability_uses_pre_topk_distribution():
    logits = torch.tensor([[0.0, 1.0, 2.0]])
    selected = torch.tensor([[2]])
    probability = _router_probs_on_indices(logits, selected, "softmax")
    expected = torch.softmax(logits, dim=-1).gather(1, selected)
    torch.testing.assert_close(probability, expected)
    assert probability.item() < 1.0


def test_layer_router_shift_matches_equation_five_and_detaches():
    router = RouterReplay()
    old = torch.tensor([[0.4, 0.2], [0.5, 0.25]], requires_grad=True)
    current = torch.tensor([[0.2, 0.1], [0.5, 0.125]], requires_grad=True)
    router.set_target_probs(old)
    signal = router._collect_rspo_signal(current, torch.tensor([True, False]))
    expected = torch.tensor([torch.log(torch.tensor(2.0)), 0.0])
    torch.testing.assert_close(signal, expected)
    assert not signal.requires_grad


def test_rspo_layer_average_exponential_floor_and_detach():
    layer_sum = torch.tensor([0.0, 2.0, float("inf")], requires_grad=True)
    delta, raw_gamma, processed_gamma = compute_rspo_weights(layer_sum, num_moe_layers=2, gamma_min=0.8)
    torch.testing.assert_close(delta, torch.tensor([0.0, 1.0, float("inf")]))
    torch.testing.assert_close(raw_gamma, torch.tensor([1.0, torch.exp(torch.tensor(-1.0)), 0.0]))
    torch.testing.assert_close(processed_gamma, torch.tensor([1.0, 0.8, 0.8]))
    assert not delta.requires_grad
    assert not raw_gamma.requires_grad
    assert not processed_gamma.requires_grad


def test_grpo_applies_router_shift_before_clipping():
    config = _actor_config()
    loss, _ = compute_policy_loss_vanilla(
        old_log_prob=torch.zeros(1, 1),
        log_prob=torch.zeros(1, 1, requires_grad=True),
        advantages=-torch.ones(1, 1),
        response_mask=torch.ones(1, 1, dtype=torch.bool),
        config=config,
        router_shift_weights=torch.tensor([[0.5]]),
    )
    # Adjusted ratio=0.5 is clipped to 0.8 for a negative advantage. If the
    # weight were incorrectly multiplied after clipping, this would be 0.5.
    torch.testing.assert_close(loss, torch.tensor(0.8))


@pytest.mark.parametrize("loss_fn", [compute_policy_loss_gspo, compute_policy_loss_geo_mean])
def test_rspo_plugs_into_sequence_objectives(loss_fn):
    config = _actor_config()
    loss, _ = loss_fn(
        old_log_prob=torch.zeros(1, 2),
        log_prob=torch.zeros(1, 2, requires_grad=True),
        advantages=torch.ones(1, 2),
        response_mask=torch.ones(1, 2, dtype=torch.bool),
        config=config,
        router_shift_weights=torch.full((1, 2), 0.9),
    )
    torch.testing.assert_close(loss, torch.tensor(-0.9))
