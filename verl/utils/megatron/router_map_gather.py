# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Bounded-memory PP collection of CPU jagged router maps."""

import torch
import torch.distributed as dist


def gather_nested_router_maps(local, group, device, *, layer_counts_by_stage=None, chunk_bytes=16 << 20):
    """Collect exact route IDs/probabilities without pickling whole batch buffers.

    All PP ranks process the same token rows. Each stage owns a possibly empty
    layer slice; VPP chunks are interleaved into global layer order. Only the
    final CPU result and a bounded communication buffer are allocated, rather
    than retaining all deserialized stage maps plus their concatenation.
    """
    values = local.values()
    tokens, local_layers, topk = values.shape
    world_size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    count = torch.tensor([local_layers], dtype=torch.int64, device=device)
    counts = [torch.empty_like(count) for _ in range(world_size)]
    dist.all_gather(counts, count, group=group)
    counts = [int(item.item()) for item in counts]
    if layer_counts_by_stage is None:
        layer_counts_by_stage = [[n] for n in counts]
    if len(layer_counts_by_stage) != world_size or any(
        sum(chunks) != n for chunks, n in zip(layer_counts_by_stage, counts, strict=True)
    ):
        raise ValueError("PP router layer counts do not match the VPP layer assignment")
    vp_size = len(layer_counts_by_stage[0])
    if any(len(chunks) != vp_size for chunks in layer_counts_by_stage):
        raise ValueError("All PP stages must have the same number of VPP chunks")

    output = torch.empty((tokens, sum(counts), topk), dtype=values.dtype, device="cpu")
    # Map each sender's contiguous local layer blocks to global VPP order.
    destinations = [[] for _ in counts]
    local_offsets = [0] * world_size
    global_offset = 0
    for vp in range(vp_size):
        for pp in range(world_size):
            n = layer_counts_by_stage[pp][vp]
            destinations[pp].append((local_offsets[pp], global_offset, n))
            local_offsets[pp] += n
            global_offset += n

    for pp, layers in enumerate(counts):
        if layers == 0 or tokens == 0:
            continue
        bytes_per_token = layers * topk * values.element_size()
        rows = max(1, chunk_bytes // bytes_per_token)
        buffer = torch.empty((min(rows, tokens), layers, topk), dtype=values.dtype, device=device)
        for start in range(0, tokens, rows):
            end = min(start + rows, tokens)
            payload = buffer[: end - start]
            if rank == pp:
                payload.copy_(values[start:end])
            # NCCL has no int16 datatype; uint8 preserves IDs and FP32 bits alike.
            dist.broadcast(payload.view(torch.uint8), src=dist.get_global_rank(group, pp), group=group)
            received = payload.cpu()
            for source, destination, n in destinations[pp]:
                output[start:end, destination : destination + n].copy_(received[:, source : source + n])
            del received
        del buffer
    return torch.nested.nested_tensor_from_jagged(output, offsets=local.offsets().cpu())
