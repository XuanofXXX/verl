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

"""Router replay addressed through the forwarded model rather than the global router list.

Every ``RouterReplay`` appends itself to the process-global ``RouterReplay.router_instances``, so
when a build registers routers that are not part of the final model
for Qwen3-VL — that list is longer than the model's local layer count and a positional slice of it
addresses the wrong objects. Replay targets then land on orphans while the real routers keep an
unset ``target_topk_idx``, and the action toggle never reaches the routers that actually forward.

Megatron-Core is not importable in the lightweight CPU CI image, so the ``megatron.core`` surfaces
``router_replay_utils`` needs at import are stubbed with ``MagicMock`` via ``sys.modules``
(``setdefault``, so a real install wins), along with ``verl.models.mcore.util`` — importing it for
real pulls in the whole Megatron model-provider registry. The sequence-parallel scatter and the
pack/unpack are monkeypatched to identity so the tests exercise the addressing, not the tensor
plumbing (that is covered by the GPU and e2e suites).
"""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

for _mod in (
    "megatron",
    "megatron.core",
    "megatron.core.pipeline_parallel",
    "megatron.core.pipeline_parallel.schedules",
    "megatron.core.pipeline_parallel.utils",
    "megatron.core.tensor_parallel",
    "megatron.core.transformer",
    "megatron.core.transformer.moe",
    "megatron.core.transformer.moe.moe_utils",
    "megatron.core.transformer.moe.router",
    "megatron.core.transformer.moe.token_dispatcher",
    "megatron.core.transformer.transformer_config",
    "megatron.core.transformer.transformer_layer",
    "verl.models.mcore.util",
):
    sys.modules.setdefault(_mod, MagicMock())


from verl.utils.megatron import router_replay_utils  # noqa: E402
from verl.utils.megatron.router_replay_patch import RouterReplay, RouterReplayAction  # noqa: E402

NUM_LAYERS = 4
NUM_TOKENS = 3
TOPK = 2


class FakeTopKRouter(torch.nn.Module):
    """Stands in for Megatron's ``TopKRouter``: owns a ``router_replay`` and the 1-based
    ``layer_number`` its transformer layer assigns it."""

    def __init__(self, layer_number):
        super().__init__()
        self.layer_number = layer_number
        self.router_replay = RouterReplay()


def _build_model():
    return torch.nn.ModuleList([FakeTopKRouter(layer_number) for layer_number in range(1, NUM_LAYERS + 1)])


def _routers(model):
    return [module.router_replay for module in model]


@pytest.fixture
def orphans_then_model(monkeypatch):
    """Register routers that never make it into the model, then build the model — the registration
    order a preliminary model build can produce."""
    monkeypatch.setattr(router_replay_utils, "TopKRouter", FakeTopKRouter)
    RouterReplay.router_instances.clear()
    orphans = [RouterReplay() for _ in range(NUM_LAYERS)]
    model = _build_model()
    yield orphans, model
    RouterReplay.router_instances.clear()


@pytest.fixture
def tf_config(monkeypatch):
    monkeypatch.setattr(router_replay_utils, "device_name", "cpu")
    monkeypatch.setattr(router_replay_utils, "preprocess_packed_seqs", lambda x, mask, **kwargs: (x, None))
    monkeypatch.setattr(router_replay_utils, "scatter_to_sequence_parallel_region", lambda x: x)
    return SimpleNamespace(fp8=None, num_layers=NUM_LAYERS, moe_layer_freq=1)


def test_targets_are_written_to_the_forwarded_models_own_routers(orphans_then_model, tf_config):
    orphans, model = orphans_then_model

    # [1, tokens, layers, topk], with every row of layer i filled with i.
    layers_topk_idx = torch.zeros(1, NUM_TOKENS, NUM_LAYERS, TOPK, dtype=torch.int64)
    for layer in range(NUM_LAYERS):
        layers_topk_idx[:, :, layer, :] = layer

    attention_mask = torch.ones(1, NUM_TOKENS, dtype=torch.bool)
    router_replay_utils.set_router_replay_data(layers_topk_idx, attention_mask, tf_config, vp_rank=0, model=model)

    for layer, router in enumerate(_routers(model)):
        assert torch.equal(router.target_topk_idx, torch.full((NUM_TOKENS, TOPK), layer, dtype=torch.int64))
    assert all(orphan.target_topk_idx is None for orphan in orphans)


@pytest.mark.parametrize("locked", [False, True])
def test_margin_round_trip_with_strict_rollout_probes(orphans_then_model, tf_config, monkeypatch, locked):
    _, model = orphans_then_model
    monkeypatch.setattr(router_replay_utils, "gather_from_sequence_parallel_region", lambda x, **kw: x)
    monkeypatch.setattr(router_replay_utils, "postprocess_packed_seqs", lambda x, *args, **kw: x)
    rollout = torch.tensor([0, 1]).expand(1, NUM_TOKENS, NUM_LAYERS, TOPK).clone()
    mask = torch.ones(1, NUM_TOKENS, dtype=torch.bool)
    cfg = SimpleNamespace(lock_old=locked)
    saved = []

    def prepare(*, forward_only, probe):
        RouterReplay.clear_global_indices()
        margin, record, reuse = router_replay_utils.margin_replay_options(
            cfg, forward_only=forward_only, diagnostic_pass=probe
        )
        router_replay_utils.set_router_replay_data(
            saved[0] if reuse else rollout,
            mask,
            tf_config,
            model=model,
            replay_margin=0.1 if margin else None,
            record_selected=record,
        )

    def select(router, row):
        scores = torch.tensor(row).expand(NUM_TOKENS, -1)
        router.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        return router.get_replay_topk(scores, TOPK, default_compute_topk=lambda x, k, **kw: x.topk(k))[1]

    old, new = [1.0, 0.0, 2.0, 1.05], [0.0, 3.0, 0.1, 4.0]
    # Final IDs differ from both rollout [0,1] and the unmodified old top-k [2,3].
    prepare(forward_only=True, probe=False)
    for router in _routers(model):
        assert select(router, old)[0].tolist() == [2, 0]
    if locked:
        router_replay_utils.merge_router_topk_indices(mask, mask.long(), saved, tf_config, model=model)
    # Both diagnostic passes are inference, including the one at the new weights.
    for logits in (old, new):
        prepare(forward_only=True, probe=True)
        for router in _routers(model):
            assert select(router, logits)[0].tolist() == [0, 1]
            assert router.recorded_topk_idx is None
    prepare(forward_only=False, probe=False)
    for router in _routers(model):
        assert select(router, new)[0].tolist() == ([2, 0] if locked else [3, 1])
    assert rollout[0, 0, 0].tolist() == [0, 1]


def test_action_is_toggled_on_the_forwarded_models_own_routers(orphans_then_model):
    orphans, model = orphans_then_model

    router_replay_utils.set_model_router_replay_action(model, RouterReplayAction.REPLAY_BACKWARD)

    assert all(router.router_replay_action == RouterReplayAction.REPLAY_BACKWARD for router in _routers(model))
    assert all(orphan.router_replay_action is None for orphan in orphans)


def test_mtp_routers_are_not_addressed(orphans_then_model):
    """MTP layers restart layer numbering at 1, so they would alias decoder layer 1."""
    _, decoder = orphans_then_model
    model = torch.nn.Module()
    model.decoder, model.mtp = decoder, torch.nn.ModuleList([FakeTopKRouter(1)])

    router_replay_utils.set_model_router_replay_action(model, RouterReplayAction.REPLAY_BACKWARD)

    assert [ln for ln, _ in router_replay_utils.iter_model_routers(model)] == list(range(1, NUM_LAYERS + 1))
    assert model.mtp[0].router_replay.router_replay_action is None


def test_reference_data_and_mask_follow_model_routers(orphans_then_model, tf_config):
    orphans, model = orphans_then_model
    routes = torch.zeros(1, NUM_TOKENS, NUM_LAYERS, TOPK, dtype=torch.int64)
    probs = torch.rand(routes.shape, dtype=torch.bfloat16)
    baseline = torch.ones_like(routes)
    mask = torch.tensor([[True, True, False]])
    router_replay_utils.set_router_replay_data(
        routes,
        torch.ones_like(mask),
        tf_config,
        model=model,
        replay_mask=mask,
        layers_topk_probs=probs,
        native_layers_topk_idx=baseline,
    )
    for layer, router in enumerate(_routers(model)):
        torch.testing.assert_close(router.target_topk_probs, probs[0, :, layer])
        torch.testing.assert_close(router.native_baseline_idx, baseline[0, :, layer])
        torch.testing.assert_close(router.target_replay_mask, mask[0])
    assert all(router.target_topk_probs is None and router.native_baseline_idx is None for router in orphans)
    router_replay_utils.set_model_router_replay_action(model, RouterReplayAction.OBSERVE)
    assert router_replay_utils.RouterReplayHelper.is_observe_action(tf_config, model=model)


@pytest.mark.parametrize("action", [RouterReplayAction.REPLAY_FORWARD, RouterReplayAction.OBSERVE])
def test_mask_and_sentinel_exclude_metrics_without_changing_native_rows(action):
    router = RouterReplay()
    router.drift_metric_enabled = True
    router.regret_collection_enabled = True
    router.token_dropout_mode = True
    router.native_baseline_capture_enabled = True
    router.set_router_replay_action(action)
    router.set_target_indices(torch.tensor([[0], [0], [-1]]), replay_mask=torch.tensor([True, False, True]))
    logits = torch.tensor([[1.0, 4.0, 2.0], [1.0, 4.0, 2.0], [1.0, 4.0, 2.0]], requires_grad=True)

    def native(scores, k, **kwargs):
        return torch.topk(scores, k, dim=1)

    probs, indices = router.get_replay_topk(logits, 1, default_compute_topk=native, logits_for_observe=logits)
    expected = (
        torch.tensor([[0], [1], [1]])
        if action == RouterReplayAction.REPLAY_FORWARD
        else torch.ones(3, 1, dtype=torch.long)
    )
    torch.testing.assert_close(indices, expected)
    torch.testing.assert_close(router.recorded_topk_idx, torch.ones(3, 1, dtype=torch.long))
    assert router.get_drift_stats()["total"] == 1
    torch.testing.assert_close(router._token_regret_calls.pop(), torch.tensor([1.0, 0.0, 0.0]))
    probs.sum().backward()
    torch.testing.assert_close(logits.grad, torch.zeros_like(logits).scatter(1, expected, 1.0))

    if action == RouterReplayAction.REPLAY_FORWARD:
        # Later microbatches must not overwrite the queued backward mask.
        router.set_target_indices(torch.tensor([[2], [2], [2]]), replay_mask=torch.ones(3, dtype=torch.bool))
        router.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)
        _, backward_indices = router.get_replay_topk(logits, 1, default_compute_topk=native)
        torch.testing.assert_close(backward_indices, expected)
        assert not router._token_regret_calls
        assert router.get_drift_stats()["total"] == 0  # The first read reset the counter.


def test_vpp_probability_merge_preserves_fractional_values(monkeypatch):
    monkeypatch.setattr(router_replay_utils, "get_schedule_table", lambda *args: [(0, 0), (0, 1)])
    chunks = [
        torch.nested.as_nested_tensor([torch.full((3, 1, 2), value, dtype=torch.bfloat16)], layout=torch.jagged)
        for value in (0.25, 0.75)
    ]
    merged = router_replay_utils.reorder_and_merge_vpp_layers(chunks, 1, 2, 1, dtype=None)
    assert merged.dtype == torch.bfloat16
    torch.testing.assert_close(merged.unbind()[0], torch.cat([chunk.unbind()[0] for chunk in chunks], dim=1))


def test_router_shift_uses_replay_mask_and_emits_one_signal():
    from verl.utils.megatron.router_replay_patch import _patched_topk_routing_with_score_function

    router = RouterReplay()
    router.pinew_piold_mode = True
    router.regret_collection_enabled = True
    router.old_probs_collection_enabled = True
    router.native_baseline_capture_enabled = True
    router.set_router_replay_action(RouterReplayAction.OBSERVE)
    router.set_target_indices(torch.tensor([[0], [0]]), replay_mask=torch.tensor([True, False]))
    router.set_target_probs(torch.full((2, 1), 0.5))
    logits = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    _, routing_map = _patched_topk_routing_with_score_function(
        logits,
        topk=1,
        use_pre_softmax=True,
        num_groups=None,
        group_topk=None,
        score_function="softmax",
        expert_bias=None,
        fused=False,
        router_replay=router,
        scaling_factor=1.0,
    )
    assert routing_map.tolist() == [[False, True], [False, True]]
    assert len(router._token_regret_calls) == 1
    assert router._token_regret_calls[0][0] > 0
    assert router._token_regret_calls[0][1] == 0
    torch.testing.assert_close(router.recorded_topk_probs[0, 0], logits.softmax(-1)[0, 1])
    assert router.recorded_topk_probs[1, 0] == 1


@pytest.mark.parametrize("recompute_tokens", [2, 3])
def test_observation_skips_stale_microbatch_during_recompute(monkeypatch, recompute_tokens):
    from verl.utils.megatron.router_replay_patch import suspend_routing_observation

    observer = RouterReplay()
    replay = RouterReplay()
    monkeypatch.setattr(RouterReplay, "router_instances", [observer, replay])
    observer.set_router_replay_action(RouterReplayAction.OBSERVE)
    observer.drift_metric_enabled = True
    replay.set_router_replay_action(RouterReplayAction.REPLAY_BACKWARD)
    native = lambda scores, topk, **kwargs: torch.topk(scores, topk, dim=1)
    # A's original forward is observed exactly once.
    logits_a = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    observer.set_target_indices(torch.tensor([[1], [0]]))
    observer.get_replay_topk(logits_a, 1, default_compute_topk=native)
    count = observer._drift.total
    assert count > 0
    # B overwrites the targets before A is recomputed. Cover both different
    # lengths and equal lengths, where shape checks cannot catch stale targets.
    observer.set_target_indices(torch.zeros((recompute_tokens, 1), dtype=torch.long))
    logits = torch.tensor([[0.0, 1.0]]).repeat(2, 1)
    with suspend_routing_observation():
        assert observer.router_replay_action is None
        assert replay.router_replay_action == RouterReplayAction.REPLAY_BACKWARD
        probs, indices = observer.get_replay_topk(logits, 1, default_compute_topk=native)
        torch.testing.assert_close(indices, native(logits, 1)[1])
        probs.sum().item()
    assert observer._drift.total == count
    assert not observer._drift_shape_warning_emitted
    assert observer.router_replay_action == RouterReplayAction.OBSERVE
    with pytest.raises(RuntimeError, match="recompute failed"):
        with suspend_routing_observation():
            raise RuntimeError("recompute failed")
    assert observer.router_replay_action == RouterReplayAction.OBSERVE


def test_checkpoint_backward_suspends_observation():
    import ast
    from pathlib import Path

    # Verify the installed Megatron checkpoint patch invokes the guard around
    # recomputation, without importing GPU-only model dependencies.
    path = Path(__file__).resolve().parents[3] / "verl/models/mcore/patch.py"
    tree = ast.parse(path.read_text())
    install = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "apply_patch_megatron_recomputation_backward"
    )
    backward = next(n for n in install.body if isinstance(n, ast.FunctionDef) and n.name == "patch_backward")
    guarded = next(
        n
        for n in ast.walk(backward)
        if isinstance(n, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Name)
            and item.context_expr.func.id == "suspend_routing_observation"
            for item in n.items
        )
    )
    assert any(
        isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "run_function"
        for n in ast.walk(guarded)
    )


@pytest.mark.parametrize("cp_size", [1, 8])
@pytest.mark.parametrize("mode", ["R3", "R2", "R2.5"])
@pytest.mark.parametrize("observe", [False, True])
def test_v1_ling_forward_routes_logical_layers_to_physical_moe(monkeypatch, tf_config, cp_size, mode, observe):
    """Execute V1's real forward_step up to dispatch, without GPU model execution.

    Simulate alignment padding without distributed collectives.
    """
    import ast
    from pathlib import Path

    monkeypatch.setattr(router_replay_utils, "TopKRouter", FakeTopKRouter)
    pattern = "".join(("+" if (i + 1) % 4 == 0 else "K") + ("-" if i == 0 else "E") for i in range(24))
    tf_config.num_layers = 48
    tf_config.hybrid_layer_pattern = pattern
    tf_config.moe_layer_freq = [int(symbol == "E") for symbol in pattern]
    tf_config.context_parallel_size = cp_size
    logical_layers = list(range(1, 24))
    model = torch.nn.ModuleList([FakeTopKRouter(2 * i + 2) for i in logical_layers])
    hf_config = SimpleNamespace(model_type="bailing_hybrid", num_hidden_layers=24)
    nested = lambda parts: torch.nested.as_nested_tensor(parts, layout=torch.jagged)
    input_ids = nested([torch.arange(4), torch.arange(3)])
    rows = torch.arange(24).view(1, 24, 1).expand(3, 24, 2).clone()
    routes = (
        nested([rows, rows.clone()])
        if mode == "R3"
        else nested([rows[:1, 1:].expand(4, 23, 2).clone(), rows[:, 1:].clone()])
    )
    baseline = nested([torch.arange(1, 24).view(1, 23, 1).expand(n, 23, 2).clone() for n in (4, 3)])
    probs = nested([part.float() / 100 for part in baseline.unbind()])

    def pack(x, **kwargs):
        values = x.values()
        if cp_size > 1:
            # Model one zero-filled alignment row after the last real token.
            values = torch.cat([values, torch.zeros_like(values[:1])])
        return values.unsqueeze(0), None, None

    monkeypatch.setattr(router_replay_utils, "preprocess_thd_engine", pack)
    helper = router_replay_utils.RouterReplayHelper
    monkeypatch.setattr(helper, "is_replay_backward_action", lambda *args, **kwargs: False)
    monkeypatch.setattr(helper, "is_replay_forward_action", lambda *args, **kwargs: not observe)
    monkeypatch.setattr(helper, "is_observe_action", lambda *args, **kwargs: observe)

    class ReachedModelForward(Exception):
        pass

    def dispatch(*args, **kwargs):
        router_replay_utils.set_router_replay_data(*args, **kwargs)
        raise ReachedModelForward

    path = Path(__file__).resolve().parents[3] / "verl/workers/engine/megatron/transformer_impl.py"
    tree = ast.parse(path.read_text())
    engine = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "MegatronEngineWithLMHead"
    )
    forward = next(node for node in engine.body if isinstance(node, ast.FunctionDef) and node.name == "forward_step")
    namespace = {
        "get_device_id": lambda: "cpu",
        "torch": torch,
        "tu": SimpleNamespace(get_non_tensor_data=lambda data, key, default=None: data.get(key, default)),
        "DatasetPadMode": SimpleNamespace(NO_PADDING="no_padding"),
        "unwrap_model": lambda model: model,
        "RouterReplayHelper": helper,
        "align_r3_router_replay_data": router_replay_utils.align_r3_router_replay_data,
        "build_r3_replay_mask": router_replay_utils.build_r3_replay_mask,
        "set_router_replay_data": dispatch,
    }
    exec("from __future__ import annotations\n" + ast.unparse(forward), namespace)

    class Batch(dict):
        def to(self, device):
            return self

    batch = Batch(temperature=1.0, response_mask=torch.ones(2, 2, dtype=torch.bool))
    if mode == "R2.5":
        batch.update(replay_locked_old=True, r25_old_experts=routes)
    owner = SimpleNamespace(
        engine_config=SimpleNamespace(
            use_fused_kernels=False,
            pad_to_length=False,
            dynamic_context_parallel=False,
            router_replay=SimpleNamespace(mode=mode),
        ),
        model_config=SimpleNamespace(hf_config=hf_config),
        tf_config=tf_config,
        enable_routing_replay=not observe,
        enable_routing_observation=observe,
        _rollout_layer_indices=None,
        _get_context_parallel_layout=lambda model: "zigzag",
        prepare_model_inputs=lambda batch: dict(
            input_ids=input_ids,
            attention_mask=None,
            multi_modal_inputs=None,
            loss_mask=batch["response_mask"],
            routed_experts=None if mode == "R2.5" else routes,
            old_router_probs=probs,
            old_native_experts=baseline,
        ),
    )
    with pytest.raises(ReachedModelForward):
        namespace["forward_step"](owner, iter([batch]), model, None, None)
    for logical, router in zip(logical_layers, _routers(model), strict=True):
        expected = torch.full((7, 2), logical, dtype=torch.long)
        expected_mask = torch.ones(7, dtype=torch.bool)
        if mode == "R3":
            expected[3] = 0  # Missing final route; replay mask excludes it.
            expected_mask[[3, 6]] = False
        if cp_size > 1:
            expected_mask = torch.cat([expected_mask, torch.tensor([False])])
        torch.testing.assert_close(router.target_replay_mask, expected_mask)
        torch.testing.assert_close(router.target_topk_idx[:7], expected)
        torch.testing.assert_close(router.target_topk_probs[:7], torch.full((7, 2), logical / 100))
        torch.testing.assert_close(router.native_baseline_idx[:7], torch.full((7, 2), logical, dtype=torch.long))
    # Conversion must not mutate routes stored in the replay buffer.
    assert routes.unbind()[0].shape[1] == (24 if mode == "R3" else 23)


def test_ling_r3_rejects_already_compacted_or_invalid_layout():
    config = SimpleNamespace(
        num_layers=48,
        hybrid_layer_pattern="K-" + "KE" * 23,
        moe_layer_freq=[0, 0] + [0, 1] * 23,
    )
    hf = SimpleNamespace(model_type="bailing_hybrid", num_hidden_layers=24)
    ids = torch.nested.as_nested_tensor([torch.arange(3)], layout=torch.jagged)
    routes = torch.nested.as_nested_tensor([torch.zeros(3, 23, 2, dtype=torch.int64)], layout=torch.jagged)
    with pytest.raises(ValueError, match="24 logical rollout layers"):
        router_replay_utils.align_r3_router_replay_data(routes, ids, hf_config=hf, tf_config=config)
    config.hybrid_layer_pattern = "E" * 48
    with pytest.raises(ValueError, match="Unsupported Ling HybridModel"):
        router_replay_utils.align_r3_router_replay_data(routes, ids, hf_config=hf, tf_config=config)


@pytest.mark.parametrize("model_type", ["bailing_hybrid", "qwen3_moe"])
def test_r3_keeps_one_to_one_layer_layout(model_type):
    routes = torch.nested.as_nested_tensor([torch.arange(24).view(3, 4, 2)], layout=torch.jagged)
    ids = torch.nested.as_nested_tensor([torch.arange(3)], layout=torch.jagged)
    aligned = router_replay_utils.align_r3_router_replay_data(
        routes,
        ids,
        hf_config=SimpleNamespace(model_type=model_type, num_hidden_layers=4),
        tf_config=SimpleNamespace(num_layers=4),
    )
    torch.testing.assert_close(aligned.values(), routes.values())
