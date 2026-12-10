# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise native MCore routing with verl's V1 replay controller on CPU."""

from types import SimpleNamespace

import pytest
import torch

import verl.models.mcore  # noqa: F401 -- optional-kernel compatibility

# isort: split

from megatron.core.transformer.moe import router as native

from verl.utils.megatron import router_replay_patch as patch


@pytest.fixture
def native_patch(monkeypatch):
    if not hasattr(native.TopKRouter, "_hash_routing"):
        pytest.skip("requires native hash/replay router API")
    # Register restoration before the production installer mutates these symbols.
    for owner, names in (
        (native, ["RouterReplay", "topk_routing_with_score_function"]),
        (native.TopKRouter, ["_hash_routing", "_router_replay_patched"]),
        (patch.MoEAlltoAllTokenDispatcher, ["preprocess", "_preprocess_patched"]),
    ):
        for name in names:
            if hasattr(owner, name):
                monkeypatch.setattr(owner, name, getattr(owner, name))
            else:
                monkeypatch.setattr(owner, name, None, raising=False)
                delattr(owner, name)
    monkeypatch.setattr(patch.RouterReplay, "router_instances", [])
    patch.apply_router_replay_patch()


def make_router(fused):
    router = native.TopKRouter.__new__(native.TopKRouter)
    torch.nn.Module.__init__(router)
    router.config = SimpleNamespace(
        num_moe_experts=4,
        moe_router_pre_softmax=False,
        moe_router_num_groups=2,
        moe_router_group_topk=1,
        moe_router_topk_scaling_factor=2.5,
        moe_router_fusion=fused,
        moe_token_dispatcher_type="alltoall",
        moe_expert_capacity_factor=None,
    )
    router.topk = 2
    router.score_function = "sigmoid"
    router.expert_bias = torch.zeros(4)
    router.is_hash_layer = False
    router.routing_type = "none"
    router.router_replay = patch.RouterReplay()
    router.apply_z_loss = lambda logits, **kwargs: logits
    router._apply_expert_bias = lambda *args, **kwargs: None
    router.eval()
    return router


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("pre_softmax", [False, True])
def test_margin_replay_selection_weights_and_recompute(monkeypatch, locked, pre_softmax):
    from verl.utils.megatron.router_replay_utils import gather_and_clear_drift_stats

    monkeypatch.setattr("verl.utils.megatron.router_replay_utils.device_name", "cpu")
    monkeypatch.setattr(patch.RouterReplay, "router_instances", [])
    router = patch.RouterReplay()
    rollout = torch.tensor([[0, 1], [0, 1], [-1, -1], [0, 1]])
    router.set_target_indices(rollout, replay_mask=torch.tensor([True, True, True, False]))
    router.set_router_replay_action(patch.RouterReplayAction.REPLAY_FORWARD)
    router.replay_margin = 0.1
    router.record_selected = locked
    router.cache_backward_routes = False
    router.drift_metric_enabled = True
    router.set_drift_layer_idx(0)

    def route(logits):
        return patch._patched_topk_routing_with_score_function(
            logits, 2, pre_softmax, None, None, "softmax", None, False, router, 1.0
        )

    # Near tie retains expert 1, a larger gap switches to 2. Sentinel and masked rows stay native.
    old = torch.tensor([[2.0, 1.0, 1.05], [2.0, 1.0, 1.2], [2.0, 1.0, 1.05], [2.0, 1.0, 1.05]])
    expected = torch.tensor([[0, 1], [0, 2], [0, 2], [0, 2]])
    original = old.clone()
    _, mask = route(old)
    assert torch.equal(mask, torch.zeros_like(mask).scatter(1, expected, True))
    assert torch.equal(old, original)
    stats = gather_and_clear_drift_stats(SimpleNamespace(num_layers=1), margin_metrics=True)["router_metrics"]
    assert stats["r2_5/rollout_retention_rate"] == [0.75]
    assert stats["r2_5/expert_overlap"] == [0.75]
    assert stats["r2_5/native_override_rate"] == [0.5]
    assert stats["r2_5/routing_regret"][0] == pytest.approx(0.025, abs=1e-6)
    assert router.margin_stats is None
    if locked:
        assert torch.equal(router.recorded_topk_idx, expected)
        router.set_target_indices(router.recorded_topk_idx)
        router.replay_margin = None
        router.record_selected = False
    else:
        assert router.recorded_topk_idx is None
        expected[0, 1] = 2
    router.drift_metric_enabled = False
    router.cache_backward_routes = True
    new = old.clone()
    new[0, 2] = 1.3
    new.requires_grad_()
    probs, mask = route(new)
    chosen = new.gather(1, expected)
    weights = new.softmax(-1).gather(1, expected) if pre_softmax else chosen.softmax(-1)
    reference = torch.zeros_like(new).scatter(1, expected, weights)
    torch.testing.assert_close(probs, reference)
    router.set_router_replay_action(patch.RouterReplayAction.REPLAY_BACKWARD)
    router.set_target_indices(torch.zeros_like(rollout))
    recomputed, recomputed_mask = route(new)
    assert torch.equal(mask, recomputed_mask)
    torch.testing.assert_close(recomputed, reference)
    torch.testing.assert_close(
        torch.autograd.grad(recomputed.square().sum(), new)[0], torch.autograd.grad(reference.square().sum(), new)[0]
    )


def test_margin_config_and_endpoints(monkeypatch):
    from verl.workers.config.engine import EngineRouterReplayConfig

    cfg = EngineRouterReplayConfig(mode="R2.5")
    assert cfg.margin == 0.1 and not cfg.lock_old
    for margin in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="margin"):
            EngineRouterReplayConfig(mode="R2.5", margin=margin)
    assert EngineRouterReplayConfig(mode="R2.5", logprob_decomposition_interval=1).logprob_decomposition_interval == 1
    monkeypatch.setattr(patch.RouterReplay, "router_instances", [])
    router = patch.RouterReplay()
    logits = torch.tensor([[2.0, 1.0, 1.1]])
    native, rollout = torch.tensor([[0, 2]]), torch.tensor([[0, 1]])
    for margin, expected in [(0.0, native), (0.1, native), (0.11, rollout)]:
        router.replay_margin = margin
        assert torch.equal(router._select_margin_routes(logits, native, rollout, torch.tensor([True])), expected)


@pytest.mark.parametrize("fused", [True, False])
def test_native_record_replay_and_probability_capture(native_patch, fused, monkeypatch):
    routers = [make_router(fused) for _ in range(23)]
    logits = torch.tensor([[[3.0, 2.0, -1.0, -2.0]], [[-2.0, -1.0, 2.0, 3.0]]])
    patch.RouterReplay.set_global_router_replay_action(patch.RouterReplayAction.RECORD)
    patch.RouterReplay.set_old_probs_collection_enabled(True)
    for router in routers:
        probs, routing_map = router.routing(logits)
        replay = router.router_replay
        assert replay.get_recorded_indices().shape == (2, 2)
        torch.testing.assert_close(
            replay.recorded_topk_probs, logits.reshape(-1, 4).sigmoid().gather(1, replay.recorded_topk_idx)
        )
        old_indices = replay.recorded_topk_idx.clone()
        replay.set_target_indices(old_indices)
        replay.set_native_baseline_indices(old_indices)
        replay.set_router_replay_action(patch.RouterReplayAction.REPLAY_FORWARD)
        changed_logits = (-logits).requires_grad_()
        replay_probs, replay_map = router.routing(changed_logits)
        assert torch.equal(replay_map, routing_map)
        replay_probs.square().sum().backward()
        assert torch.isfinite(changed_logits.grad).all()
    assert all(item is not None for item in patch.RouterReplay.get_recorded_data())

    # V1 calls this collector after forward to construct its cached route batch.
    from verl.utils.megatron import router_replay_utils as utils

    for i, router in enumerate(routers):
        router.layer_number = 4 + 2 * i
    model = torch.nn.ModuleList(routers)
    monkeypatch.setattr(utils, "device_name", "cpu")
    monkeypatch.setattr(utils, "gather_from_sequence_parallel_region", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(utils, "preprocess_packed_seqs", lambda ids, mask, **kwargs: (ids, None))
    monkeypatch.setattr(utils, "postprocess_packed_seqs", lambda tensor, *args, **kwargs: tensor)
    recorded = []
    utils.merge_router_topk_indices(
        torch.ones(1, 2, dtype=torch.bool),
        torch.ones(1, 2, dtype=torch.long),
        recorded,
        SimpleNamespace(fp8=None),
        vp_rank=0,
        model=model,
    )
    assert recorded[0].shape == (1, 2, 23, 2)
    torch.testing.assert_close(recorded[0][0, :, 0].long(), routers[0].router_replay.recorded_topk_idx)


def test_native_routing_without_verl_controller_is_unchanged(native_patch):
    router = make_router(False)
    router.router_replay = None
    logits = torch.tensor([[3.0, 2.0, -1.0, -2.0]])
    kwargs = dict(topk=2, score_function="sigmoid", num_groups=2, group_topk=1)
    expected = native.topk_routing_with_score_function.__wrapped__(logits, **kwargs)
    actual = native.topk_routing_with_score_function(logits, **kwargs)
    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference)


def test_diagnostic_replay_leaves_native_routes_and_gradients_unchanged(native_patch):
    router = make_router(False)
    router.router_replay.native_when_idle = True
    logits = torch.tensor([[[3., 2., -1., -2.]], [[-2., -1., 2., 3.]]], requires_grad=True)
    controller = router.router_replay
    router.router_replay = None
    baseline, routes = router.routing(logits)
    gradient = torch.autograd.grad(baseline.square().sum(), logits)[0]
    router.router_replay = controller
    with torch.no_grad():
        controller.set_router_replay_action(patch.RouterReplayAction.REPLAY_FORWARD)
        controller.set_target_indices(torch.tensor([[2, 3], [0, 1]]))
        _, probe_routes = router.routing(logits)
        assert not torch.equal(routes, probe_routes)
        patch.RouterReplay.clear_global_indices()
        patch.RouterReplay.clear_global_router_replay_action()
    actual, after_routes = router.routing(logits)
    torch.testing.assert_close(after_routes, routes)
    torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
    torch.testing.assert_close(torch.autograd.grad(actual.square().sum(), logits)[0], gradient, rtol=0, atol=0)
