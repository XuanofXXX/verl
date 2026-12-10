# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise sender/relay control flow with broadcasts that complete only at a GPU fence."""

import asyncio

import pytest
import torch

from verl.checkpoint_engine import nccl_checkpoint_engine as nccl


@pytest.mark.parametrize("rank,num_senders", [(0, 2), (1, 2), (0, 1)])
@pytest.mark.parametrize(
    "sizes,expected_buckets", [((2, 2, 2, 2, 2, 2), [4, 4, 4]), ((9, 3, 2), [4, 4, 4, 2]), ((2,), [2])]
)
def test_broadcast_finishes_before_next_expert_gather(monkeypatch, rank, num_senders, sizes, expected_buckets):
    pending = False
    broadcast_sizes = []
    payloads = []
    fence_count = 0

    def enqueue(bucket):
        nonlocal pending
        pending = True
        broadcast_sizes.append(bucket.numel())
        payloads.append(bucket.clone())

    def synchronize():
        nonlocal pending, fence_count
        pending = False
        fence_count += 1

    class Broadcast:
        def __init__(self, *, bucket, metadata, **kwargs):
            self.metadata = metadata
            enqueue(bucket)

        async def wait_for_complete(self):
            # Match Ray: the kernel has been submitted, but is still running.
            return self.metadata

    def weights():
        for i, size in enumerate(sizes):
            if num_senders > 1:
                assert not pending, "Expert gather started before the previous broadcast completed"
            yield f"expert.{i}", torch.full((size,), i, dtype=torch.uint8)

    monkeypatch.setattr(nccl, "BroadcastOperation", Broadcast)
    monkeypatch.setattr(nccl.collective, "broadcast", lambda bucket, **kwargs: enqueue(bucket))
    monkeypatch.setattr(nccl.cp, "asarray", lambda tensor: tensor)
    monkeypatch.setattr(nccl.torch.cuda, "synchronize", synchronize)
    engine = nccl.NCCLCheckpointEngine.__new__(nccl.NCCLCheckpointEngine)
    engine.rank = rank
    engine.num_senders = num_senders
    engine.bucket_size = 4
    engine.send_buf = torch.zeros(4, dtype=torch.uint8)
    engine.recv_buf = torch.zeros(4, dtype=torch.uint8)
    engine.group_name = "test"
    engine.socket = None
    engine.topic = "test"

    asyncio.run(engine.send_weights(weights()))

    assert not pending, "Final bucket is still in flight when send_weights returns"
    assert broadcast_sizes == expected_buckets
    if rank == 0:
        expected = torch.cat([torch.full((size,), i, dtype=torch.uint8) for i, size in enumerate(sizes)])
        assert torch.equal(torch.cat(payloads), expected)
    if rank > 0:
        assert fence_count == len(broadcast_sizes)
    elif num_senders > 1:
        # One readiness fence and one completion fence per bucket; no per-tensor fences.
        assert fence_count == 2 * len(broadcast_sizes)
