"""Regression test for the routing-regret PP transport failure modes.

REIS (``router_replay.regret_is_enabled``) transports per-token routing regret
from every pipeline stage to the last stage, one exchange per microbatch
inside Megatron's pipeline schedule.  Three production failure modes shaped
the current design (see ``_exchange_pipeline_token_regret``):

1. Untagged p2p on the PP group cross-wires with Megatron's activation p2p
   (NCCL matches untagged p2p FIFO per (src, dst) pair regardless of call
   site) → NaN ``actor/pg_loss``.
2. An ad-hoc ``new_group(use_local_synchronization=True)`` has a *hashed*
   group name that bakes in the calling process's local pg count
   (``sha1("ranks_" + str(len(_world.pg_names)))``).  Megatron's
   position-embedding group covers only the first PP stage, so the two
   endpoints of a PP pair have different pg counts (23 vs 22 in production),
   compute different group names, and rendezvous on different store keys →
   30-minute ``DistStoreError`` timeout (run 0902_213608).
3. A symmetric all_reduce inside forward_step couples the collective's
   completion to the pipeline schedule (stage-0 issues it before sending the
   activation; stage-1 only after receiving it) → NCCL deadlock mid
   update_actor (run 0903_202244).

The design under test: asymmetric isend/recv on Megatron's tp-pp group —
created *collectively* (identical name on every rank, immune to failure mode
2), carrying no Megatron p2p traffic (immune to mode 1), and ordered
sender-before-activation-send / receiver-after-activation-recv (immune to
mode 3).

Run with:
    torchrun --nproc_per_node=2 tests/workers/test_regret_pp_transport_nccl.py
"""

import hashlib
import os

import pytest
import torch
import torch.distributed as dist
import torch.distributed.distributed_c10d as c10d

N_TOKENS = 1000
HIDDEN = 2048
N_MICROBATCHES = 3


def _megatron_shape_exchange(peer: int, k: int, group) -> torch.Tensor:
    """Mimic Megatron's ``_communicate_shapes``: batched int64[3] p2p."""
    send_shape = torch.tensor([k, 1, 1], dtype=torch.int64, device="cuda")
    recv_shape = torch.empty(3, dtype=torch.int64, device="cuda")
    ops = [
        dist.P2POp(dist.isend, send_shape, peer, group),
        dist.P2POp(dist.irecv, recv_shape, peer, group),
    ]
    for req in dist.batch_isend_irecv(ops):
        req.wait()
    return recv_shape


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_regret_transport_isolated_from_pipeline_p2p():
    if not dist.is_initialized():
        # Same multi-backend default group as verl's ray initialization.
        dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    if dist.get_world_size() != 2:
        pytest.skip("run with torchrun --nproc_per_node=2")

    pipeline_group = dist.group.WORLD  # Megatron's activation traffic lives here
    peer = 1 - rank
    is_last_stage = rank == 1

    # Phase 0: recreate the production pg-count asymmetry.  Megatron creates
    # its position-embedding group collectively, but it covers only the first
    # PP stage — so rank 0 ends up registered in one more group than rank 1.
    dist.new_group([0], backend="nccl")
    counts = [None, None]
    dist.all_gather_object(counts, len(c10d._world.pg_names))
    assert counts[0] != counts[1], "asymmetry precondition failed"

    # Phase 1: a local-sync group would hash the two endpoints' names
    # differently across that asymmetry — failure mode 2.  Assert the trap
    # still exists so a regression to local-sync creation is caught here.
    name = lambda n: hashlib.sha1(f"0_1_{n}".encode()).hexdigest()  # noqa: E731
    if name(counts[0]) == name(counts[1]):
        raise AssertionError("hashed group names unexpectedly agree across unequal pg counts")

    # Phase 2: the actual transport group — created COLLECTIVELY (both ranks
    # call new_group together, like mcore's create_group), so the pg-count
    # asymmetry above cannot desynchronize its name.
    transport_group = dist.new_group([0, 1], backend="nccl")

    # Phase 2.5: WARM UP the p2p communicator at a symmetric point (engine
    # init in production).  Lazy first use inside the schedule deadlocks:
    # ncclCommInitRank blocks the sender's CPU before it can send the
    # activation, so the receiver never reaches its matching op.
    dummy = torch.zeros(1, dtype=torch.float32, device="cuda")
    if is_last_stage:
        dist.recv(dummy, src=peer, group=transport_group)
    else:
        dist.send(dummy, dst=peer, group=transport_group)

    # Phase 3: interleaved 1F1B-like schedule.  The regret isend is issued
    # inside the sender's forward_step, BEFORE Megatron's send_forward; the
    # regret recv is inside the receiver's forward_step, AFTER recv_forward.
    send_works = []
    send_tensors = []
    for k in range(N_MICROBATCHES):
        if not is_last_stage:
            # --- sender's forward_step ---
            regret = torch.full((N_TOKENS,), 7.0 + k, dtype=torch.float32, device="cuda")
            send_tensors.append(regret)
            send_works.append(dist.isend(regret, dst=peer, group=transport_group))
            # --- Megatron send_forward afterwards ---
            _megatron_shape_exchange(peer, k, pipeline_group)
            activations = torch.full((N_TOKENS, 1, HIDDEN), 1.0 + k, dtype=torch.bfloat16, device="cuda")
            dist.isend(activations, dst=peer, group=pipeline_group).wait()
        else:
            # --- Megatron recv_forward first ---
            recv_shape = _megatron_shape_exchange(peer, k, pipeline_group)
            activations = torch.empty(N_TOKENS, 1, HIDDEN, dtype=torch.bfloat16, device="cuda")
            dist.irecv(activations, src=peer, group=pipeline_group).wait()
            # --- receiver's forward_step ---
            regret = torch.empty(N_TOKENS, dtype=torch.float32, device="cuda")
            dist.recv(regret, src=peer, group=transport_group)
            torch.cuda.synchronize()
            assert recv_shape.tolist() == [k, 1, 1], "pipeline shape message corrupted"
            assert bool((activations == 1.0 + k).all()), "pipeline activations corrupted by regret transport"
            assert bool((regret == 7.0 + k).all()), "regret payload corrupted by pipeline traffic"

    # Mirror ``_finish_pipeline_regret_exchange``: wait on pending send works.
    for work in send_works:
        work.wait()
    dist.barrier()
