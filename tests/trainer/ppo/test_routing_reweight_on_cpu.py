# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Routing correction equations, frozen references, and existing loss integration."""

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
    compute_routing_reweight,
    compute_system_routing_delta,
    selected_router_log_probs,
)
from verl.workers.config import ActorConfig, EngineRouterReplayConfig
from verl.workers.config.engine import RoutingReweightConfig
from verl.workers.utils.padding import response_from_nested


@pytest.fixture(autouse=True)
def clean_registry():
    saved = RouterReplay.router_instances
    RouterReplay.router_instances = []
    yield
    RouterReplay.router_instances = saved


def config(**kwargs):
    return RoutingReweightConfig(enabled=True, mode="combined", **kwargs)


def route(router, logits):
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


@pytest.mark.parametrize("rollout,expected", [([0, 1], 0.0), ([1, 0], 0.0), ([2, 3], 5.0)])
def test_system_regret_and_geometric_probability_ratio(rollout, expected):
    logits = torch.tensor([[5.0, 3.0, 0.0, -2.0]], requires_grad=True)
    native = torch.tensor([[0, 1]])
    rollout = torch.tensor([rollout])
    delta = compute_system_routing_delta(logits, native, rollout)
    torch.testing.assert_close(delta, torch.tensor([expected]))
    gamma = torch.exp(-delta)
    log_ratio = selected_router_log_probs(logits, rollout).mean(-1) - selected_router_log_probs(logits, native).mean(-1)
    torch.testing.assert_close(gamma, log_ratio.exp())
    assert not delta.requires_grad
    assert gamma.item() <= 1


@pytest.mark.parametrize("anchor", ["megatron_old", "rollout"])
@pytest.mark.parametrize("action", [RouterReplayAction.OBSERVE, RouterReplayAction.REPLAY_FORWARD])
def test_reference_capture_and_frozen_update(anchor, action):
    router = RouterReplay()
    router.routing_reweight_config = config(policy_anchor=anchor)
    router.router_replay_action = action
    rollout = torch.tensor([[2, 3], [-1, -1], [1, 0]])
    valid = torch.tensor([True, False, True])
    router.set_target_indices(rollout, valid)
    router.old_probs_collection_enabled = True
    router.native_baseline_capture_enabled = True
    old = torch.tensor([[5.0, 3.0, 0.0, -2.0], [2.0, 1.0, 0.0, -1.0], [4.0, 3.0, 2.0, 1.0]])
    _, actual_route = route(router, old)
    old_native = router.recorded_topk_idx.clone()
    payload = router.recorded_topk_probs.clone()
    assert payload.shape == (3, 3)
    torch.testing.assert_close(payload[:, -1], torch.tensor([5.0, 0.0, 0.0]))
    expected_route = old.topk(2, dim=-1).indices if action == RouterReplayAction.OBSERVE else rollout.clone()
    expected_route[1] = old_native[1]
    expected_map = torch.zeros_like(old, dtype=torch.bool).scatter(1, expected_route, True)
    torch.testing.assert_close(actual_route, expected_map)
    anchor_ids = old_native if anchor == "megatron_old" else rollout
    torch.testing.assert_close(payload[valid, :-1], selected_router_log_probs(old[valid], anchor_ids[valid]))

    router.old_probs_collection_enabled = False
    router.native_baseline_capture_enabled = False
    router.regret_collection_enabled = True
    router.set_target_probs(payload[:, :-1])
    router.set_native_baseline_indices(old_native)
    route(router, old)
    torch.testing.assert_close(router._token_regret_calls.pop(), torch.zeros(3))
    new = old.clone()
    new[:, 0] -= 6
    new[:, 3] += 4
    route(router, new.requires_grad_())
    policy = router._token_regret_calls.pop()
    expected = torch.zeros(3)
    expected[valid] = (selected_router_log_probs(new[valid], anchor_ids[valid]) - payload[valid, :-1]).abs().mean(-1)
    torch.testing.assert_close(policy, expected)
    torch.testing.assert_close(router.recorded_topk_probs, payload)  # never overwrite old system regret
    assert not policy.requires_grad


@pytest.mark.parametrize("mode", ["none", "system", "policy", "combined"])
def test_ablation_and_coefficients(mode):
    cfg = RoutingReweightConfig(enabled=True, mode=mode, system_alpha=2.0, policy_beta=3.0)
    system = torch.tensor([0.0, 1.0, 2.0], requires_grad=True)
    policy = torch.tensor([2.0, 1.0, 0.0], requires_grad=True)
    delta, raw, weight = compute_routing_reweight(system, policy, cfg)
    expected = torch.zeros(3)
    if mode in {"system", "combined"}:
        expected += 2 * system.detach()
    if mode in {"policy", "combined"}:
        expected += 3 * policy.detach()
    torch.testing.assert_close(delta, expected)
    torch.testing.assert_close(raw, torch.exp(-expected))
    torch.testing.assert_close(weight, raw)
    if mode == "combined":
        torch.testing.assert_close(raw, torch.exp(-2 * system) * torch.exp(-3 * policy))
    assert not weight.requires_grad


def test_policy_floor_preserves_system_penalty_and_raw_gamma():
    delta, raw, weight = compute_routing_reweight(torch.tensor([2.0]), torch.tensor([3.0]), config(gamma_min=0.8))
    torch.testing.assert_close(raw, torch.exp(-delta))
    torch.testing.assert_close(weight, 0.8 * torch.exp(torch.tensor([-2.0])))
    assert weight.item() < 0.8


def test_extreme_logits_and_invalid_gamma():
    z = torch.tensor([[10000.0, -10000.0, 0.0]])
    selected = selected_router_log_probs(z, torch.tensor([[1, 2]]))
    assert torch.isfinite(selected).all()
    _, raw, weight = compute_routing_reweight(torch.tensor([float("nan"), float("inf")]), torch.zeros(2), config())
    torch.testing.assert_close(raw, torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(weight, raw)


def test_response_alignment_excludes_prompt_and_padding():
    full = torch.nested.as_nested_tensor(
        [torch.tensor([99.0, 2.0, 3.0, 88.0]), torch.tensor([77.0, 4.0, 55.0])], layout=torch.jagged
    )
    mask = torch.nested.as_nested_tensor([torch.tensor([True, False]), torch.tensor([True])], layout=torch.jagged)
    response = response_from_nested(full, mask)
    torch.testing.assert_close(response.values(), torch.tensor([2.0, 3.0, 4.0]))
    torch.testing.assert_close(response.values()[mask.values()], torch.tensor([2.0, 4.0]))


@pytest.mark.parametrize(
    "loss_fn", [compute_policy_loss_vanilla, compute_policy_loss_gspo, compute_policy_loss_geo_mean]
)
def test_existing_loss_applies_correction_once_and_masks_padding(loss_fn):
    actor = ActorConfig(strategy="megatron", rollout_n=1, ppo_micro_batch_size_per_gpu=1)
    _, _, gamma = compute_routing_reweight(torch.tensor([0.2, 100.0]), torch.tensor([0.3, 100.0]), config())
    current = torch.zeros(1, 2, requires_grad=True)
    args = dict(
        old_log_prob=torch.zeros(1, 2),
        log_prob=current,
        advantages=torch.ones(1, 2),
        response_mask=torch.tensor([[True, False]]),
        config=actor,
    )
    loss, _ = loss_fn(**args, router_shift_weights=gamma.unsqueeze(0))
    torch.testing.assert_close(loss, -torch.exp(torch.tensor(-0.5)))
    loss.backward()
    assert current.grad[0, 1] == 0
    _, _, disabled = compute_routing_reweight(torch.ones(2), torch.ones(2), RoutingReweightConfig())
    original, _ = loss_fn(**args)
    unchanged, _ = loss_fn(**args, router_shift_weights=disabled.unsqueeze(0))
    torch.testing.assert_close(original, unchanged, rtol=0, atol=0)


def test_config_and_shape_validation():
    assert not EngineRouterReplayConfig().routing_reweight.active
    assert not RoutingReweightConfig(enabled=True, mode="none").active
    for kwargs in ({"system_alpha": -1}, {"policy_beta": float("nan")}, {"gamma_min": 0}, {"policy_anchor": "new"}):
        with pytest.raises(ValueError):
            config(**kwargs)
    with pytest.raises(ValueError, match="mutually exclusive"):
        EngineRouterReplayConfig(rspo_enabled=True, routing_reweight=config())
    with pytest.raises(ValueError, match="R2"):
        EngineRouterReplayConfig(mode="R2", routing_reweight=config())
    with pytest.raises(ValueError, match="token shapes"):
        compute_routing_reweight(torch.zeros(2), torch.zeros(3), config())
    with pytest.raises(ValueError, match="matching"):
        compute_system_routing_delta(
            torch.zeros(2, 4), torch.zeros(2, 2, dtype=torch.long), torch.zeros(2, 1, dtype=torch.long)
        )


def test_engine_response_weights_and_dense_passthrough(monkeypatch):
    from types import SimpleNamespace

    from verl.workers.engine.megatron import transformer_impl as impl

    monkeypatch.setattr(impl.mpu, "is_pipeline_last_stage", lambda **_: True)
    ids = torch.nested.as_nested_tensor([torch.arange(4)], layout=torch.jagged)
    mask = torch.nested.as_nested_tensor([torch.tensor([True, False])], layout=torch.jagged)
    cached = torch.nested.as_nested_tensor([torch.tensor([90.0, 0.2, 0.8, 90.0])], layout=torch.jagged)
    data = dict(input_ids=ids, loss_mask=mask, response_mask=mask, routing_system_delta=cached, num_micro_batch=1)
    engine = SimpleNamespace(
        enable_rspo=False,
        enable_regret_is=False,
        enable_token_dropout=False,
        enable_pinew_piold_drift=False,
        enable_routing_reweight=True,
        routing_reweight=config(),
        engine_config=SimpleNamespace(dynamic_context_parallel=False),
        tf_config=SimpleNamespace(calculate_per_token_loss=False),
        prepare_model_outputs=lambda output, data: output,
        get_data_parallel_group=lambda: None,
        _pop_pipeline_token_regret=lambda: torch.tensor([90.0, 0.6, 1.2, 90.0]),
        _get_num_moe_layers=lambda: 2,
    )

    def loss_fn(model_output, **kwargs):
        if engine.enable_routing_reweight:
            torch.testing.assert_close(
                model_output["router_shift_weights"].values(), torch.exp(torch.tensor([-0.5, -1.4]))
            )
        else:
            assert "router_shift_weights" not in model_output
        return torch.tensor(2.0, requires_grad=True), {}

    _, output = impl.MegatronEngineWithLMHead.postprocess_micro_batch_func(engine, {}, data, False, loss_fn)
    metrics = output["metrics"]
    assert metrics["stability/router_drift_system/delta_max"] == pytest.approx([0.2])
    assert metrics["stability/router_drift_policy/delta_max"] == pytest.approx([0.3])
    assert metrics["stability/router_drift_combined/gamma_min"] == pytest.approx([torch.exp(torch.tensor(-0.5)).item()])
    # Dense models disable the signal before any routing tensors are required.
    engine.enable_routing_reweight = False
    data.pop("routing_system_delta")
    _, dense = impl.MegatronEngineWithLMHead.postprocess_micro_batch_func(engine, {}, data, False, loss_fn)
    assert dense["metrics"] == {}
    assert dense["loss"] == 2.0

    # GRPO's logging-only path uses the same namespace and excludes masked tokens,
    # while leaving the loss and model outputs unchanged.
    engine.enable_pinew_piold_drift = True
    _, logged = impl.MegatronEngineWithLMHead.postprocess_micro_batch_func(engine, {}, data, False, loss_fn)
    policy_metrics = logged["metrics"]
    assert set(policy_metrics) == {
        f"stability/router_drift_policy/{name}" for name in ("delta_mean", "delta_max", "gamma_mean", "gamma_min")
    }
    assert policy_metrics["stability/router_drift_policy/delta_max"] == pytest.approx([0.3])
    assert policy_metrics["stability/router_drift_policy/gamma_min"] == pytest.approx(
        [torch.exp(torch.tensor(-0.3)).item()]
    )
    assert logged["loss"] == dense["loss"]

    data["response_mask"] = torch.nested.as_nested_tensor([torch.tensor([False, False])], layout=torch.jagged)
    _, empty = impl.MegatronEngineWithLMHead.postprocess_micro_batch_func(engine, {}, data, False, loss_fn)
    assert empty["metrics"] == {}


def test_vpp_signal_reduction_preserves_microbatch_identity():
    from types import SimpleNamespace

    from verl.workers.engine.megatron.transformer_impl import MegatronEngine

    engine = SimpleNamespace(module=[None, None], _routing_vp_counters=[0, 0], _routing_vp_partial={})
    accumulate = MegatronEngine._accumulate_routing_vp_signal
    assert accumulate(engine, torch.tensor([1.0, 2.0]), 0) is None
    assert accumulate(engine, torch.tensor([3.0]), 0) is None
    torch.testing.assert_close(accumulate(engine, torch.tensor([4.0, 5.0]), 1), torch.tensor([5.0, 7.0]))
    torch.testing.assert_close(accumulate(engine, torch.tensor([6.0]), 1), torch.tensor([9.0]))
    assert not engine._routing_vp_partial
    with pytest.raises(RuntimeError, match="order"):
        accumulate(engine, torch.zeros(1), 1)


def test_hydra_config_instantiation():
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    cfg = OmegaConf.load("verl/trainer/config/engine/megatron.yaml").router_replay
    cfg.routing_reweight.enabled = True
    cfg.routing_reweight.mode = "combined"
    result = instantiate(cfg, _convert_="partial")
    assert isinstance(result.routing_reweight, RoutingReweightConfig)
    assert result.routing_reweight.active
    assert EngineRouterReplayConfig(routing_reweight=dict(enabled=True, mode="system")).routing_reweight.active


def test_gathered_reference_reduces_layers_and_detaches():
    from verl.utils.megatron.router_replay_utils import split_routing_reference

    packed = torch.tensor([[[1.0, 2.0, 0.0], [3.0, 4.0, 2.0]], [[5.0, 6.0, 4.0], [7.0, 8.0, 8.0]]], requires_grad=True)
    reference = torch.nested.nested_tensor_from_jagged(packed, offsets=torch.tensor([0, 1, 2]))
    selected, system = split_routing_reference(reference, num_moe_layers=2, topk=2)
    torch.testing.assert_close(system.values(), torch.tensor([1.0, 6.0]))
    torch.testing.assert_close(selected.values(), packed[..., :-1])
    assert not selected.requires_grad and not system.requires_grad
    assert system.values().numel() == 2  # scalar cache per input token, not a logits tensor
    with pytest.raises(ValueError, match="layer/top-k"):
        split_routing_reference(reference, num_moe_layers=3, topk=2)
    with pytest.raises(ValueError, match="layer/top-k"):
        split_routing_reference(reference, num_moe_layers=2, topk=3)


def test_ppo_loss_nested_response_integration():
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.losses import ppo_loss

    nested = lambda values: torch.nested.as_nested_tensor([torch.tensor(values)], layout=torch.jagged)
    actor = ActorConfig(strategy="megatron", rollout_n=1, ppo_micro_batch_size_per_gpu=1)
    data = TensorDict(
        dict(
            prompts=nested([1, 2]),
            responses=nested([3, 4]),
            response_mask=nested([True, False]),
            old_log_probs=nested([0.0, 0.0]),
            advantages=nested([1.0, 1.0]),
        ),
        batch_size=[1],
    )
    tu.assign_non_tensor(data, dp_size=1, batch_num_tokens=None, global_batch_size=None)
    output = dict(
        log_probs=nested([0.0, 0.0, 0.0, 0.0]),
        router_shift_weights=nested([0.7, 0.01]),
        router_shift_raw_ratio=nested([0.7, 0.01]),
    )
    loss, _ = ppo_loss(actor, output, data)
    torch.testing.assert_close(loss, torch.tensor(-0.7))
