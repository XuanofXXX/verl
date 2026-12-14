# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Check locked R2.5 route packing on CPU, including CP padding and DeepEP metadata.

Run with CUDA_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python scripts/analysis/r2_cp_padding.py
from the verl root. No model weights, distributed job or GPU needed.
All four CP ranks are simulated. This measures routing, not model log probabilities.
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch

import verl.models.mcore  # noqa: F401 -- install optional-kernel compatibility before importing MCore

# isort: split
from megatron.core.transformer.moe.token_dispatcher import _DeepepManager

from verl.utils.megatron import router_replay_patch as replay
from verl.utils.megatron import router_replay_utils as utils

CP, LAYERS, TOPK, EXPERTS = 4, 40, 8, 256


def route(router, logits):
    probs, selected = replay._patched_topk_routing_with_score_function(
        logits, TOPK, False, None, None, "softmax", None, False, router, 1.0
    )
    manager = SimpleNamespace(num_experts=EXPERTS, router_topk=TOPK, capacity_factor=None)
    _DeepepManager.setup_metadata(manager, selected, probs)
    return probs, manager.token_indices


def check(lengths):
    cfg = SimpleNamespace(num_layers=LAYERS, fp8=None, moe_layer_freq=1)
    ids = torch.nested.as_nested_tensor([torch.arange(n) for n in lengths], layout=torch.jagged)
    valid = torch.ones_like(ids, dtype=torch.bool)
    routers = [replay.RouterReplay() for _ in range(LAYERS)]
    model = object()
    packed = []
    masks = []
    scores = []
    old_outputs = []
    for rank in range(CP):
        with patch.object(utils.mpu, "get_context_parallel_rank", return_value=rank):
            mask = utils.preprocess_thd_engine(valid)[0].flatten()
        masks.append(mask)
        scores.append(torch.randn(LAYERS, len(mask), EXPERTS))
        old_outputs.append([])
        for router, logits in zip(routers, scores[-1], strict=True):
            router.set_router_replay_action(replay.RouterReplayAction.REPLAY_FORWARD)
            router.replay_margin = 0.0
            router.record_selected = True
            router.cache_backward_routes = False
            router.set_target_indices(torch.zeros(len(mask), TOPK, dtype=torch.long), mask)
            old_outputs[-1].append(route(router, logits))
        old = torch.stack([r.recorded_topk_idx for r in routers], 1).short()
        packed.append(old.unsqueeze(0).contiguous().view(torch.uint8))

    def gather(buffers, local, group):
        assert torch.equal(local, packed[-1])
        for dst, src in zip(buffers, packed, strict=True):
            dst.copy_(src)

    def walk(_):
        return enumerate(routers, 1)

    saved = []
    with (
        patch.object(utils, "iter_model_routers", walk),
        patch.object(utils.mpu, "get_context_parallel_rank", return_value=CP - 1),
        patch.object(torch.distributed, "all_gather", gather),
    ):
        utils.merge_router_topk_indices(None, ids, saved, cfg, model=model)
    n_pad = sum(int((~mask).sum()) for mask in masks)
    print(f"real={sum(lengths)} padding={n_pad} layers={LAYERS}")
    for mode in ("without_mask", "mask_padding"):
        real_diff = pad_diff = dispatch_diff = 0
        counts = torch.zeros(LAYERS, EXPERTS, dtype=torch.long)
        for rank, mask in enumerate(masks):
            with (
                patch.object(utils.mpu, "get_context_parallel_rank", return_value=rank),
                patch.object(utils, "iter_model_routers", walk),
            ):
                utils.set_router_replay_data(
                    saved[0], None, cfg, model=model, replay_mask=valid if mode == "mask_padding" else None
                )
            for layer, router in enumerate(routers):
                logits = scores[rank][layer]
                old, native_ids = old_outputs[rank][layer]
                original = packed[rank].view(torch.int16)[0, :, layer]
                assert torch.equal(router.target_topk_idx[mask], original[mask])
                assert not router.target_topk_idx[~mask].any()
                new, dispatch = route(router, logits)
                diff = (new != old).any(1)
                real_diff += int(diff[mask].sum())
                pad_diff += int(diff[~mask].sum())
                dispatch_diff += int((native_ids.sort(1).values != dispatch.sort(1).values).any(1).sum())
                counts[layer] += dispatch.flatten().bincount(minlength=EXPERTS) - native_ids.flatten().bincount(
                    minlength=EXPERTS
                )
        counts_diff = int(counts.any(1).sum())
        print(mode, f"{real_diff=} {pad_diff=} {dispatch_diff=} {counts_diff=}")
        assert real_diff == 0
        if mode == "mask_padding" or n_pad == 0:
            assert pad_diff == dispatch_diff == counts_diff == 0


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    with (
        patch.object(utils, "device_name", "cpu"),
        patch.object(utils.mpu, "get_tensor_model_parallel_world_size", return_value=1),
        patch.object(utils.mpu, "get_context_parallel_world_size", return_value=CP),
        patch.object(utils.mpu, "get_context_parallel_group", return_value=None),
        patch.object(utils, "gather_from_sequence_parallel_region", lambda x, **kwargs: x),
        patch.object(utils, "scatter_to_sequence_parallel_region", lambda x: x),
    ):
        check(range(129, 137))
        check([136] * 8)
