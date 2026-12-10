# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise the production router-map collector with real Gloo collectives."""

import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from verl.utils.megatron.router_map_gather import gather_nested_router_maps


def _worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        for dtype in (torch.int16, torch.float32):
            for assignments in ([[2], [1]], [[0], [2]], [[0], [0]], [[1, 2], [2, 0]]):
                for tokens in (0, 17):
                    counts = [sum(chunks) for chunks in assignments]
                    parts = [
                        torch.arange(tokens * n * 2).reshape(tokens, n, 2).to(dtype) + pp * 100
                        for pp, n in enumerate(counts)
                    ]
                    if tokens and counts[rank]:
                        parts[rank][0, 0, 0] = -1  # Sentinel must survive the byte transport.
                    offsets = torch.tensor([0, min(2, tokens), tokens])
                    local = torch.nested.nested_tensor_from_jagged(parts[rank], offsets=offsets)
                    calls = []
                    broadcast = dist.broadcast

                    def bounded_broadcast(tensor, *args, calls=calls, broadcast=broadcast, **kwargs):
                        calls.append(tensor.numel())
                        assert tensor.numel() <= 64
                        return broadcast(tensor, *args, **kwargs)

                    dist.broadcast = bounded_broadcast
                    try:
                        result = gather_nested_router_maps(
                            local, dist.group.WORLD, "cpu", layer_counts_by_stage=assignments, chunk_bytes=64
                        )
                    finally:
                        dist.broadcast = broadcast
                    for pp, n in enumerate(counts):
                        if tokens and n:
                            parts[pp][0, 0, 0] = -1
                    pieces = []
                    consumed = [0, 0]
                    for vp in range(len(assignments[0])):
                        for pp in range(2):
                            n = assignments[pp][vp]
                            pieces.append(parts[pp][:, consumed[pp] : consumed[pp] + n])
                            consumed[pp] += n
                    torch.testing.assert_close(result.values(), torch.cat(pieces, dim=1), rtol=0, atol=0)
                    torch.testing.assert_close(result.offsets(), offsets)
                    assert result.device.type == "cpu"
                    if tokens and sum(counts):
                        assert len(calls) > 1  # Force multiple chunks with a tiny communication budget.
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_router_maps_use_bounded_bit_exact_collectives():
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(_worker, args=(f"{directory}/store",), nprocs=2, join=True)
