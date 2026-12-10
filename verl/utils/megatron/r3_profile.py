# Copyright 2026 Individual Contributor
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

"""Actor update capture and optional PP=1 R3 microbatch timings."""

import os
import socket
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path

import torch

# A worker runs schedules serially. Keep only events and labels, never model tensors.
_pending = deque(maxlen=2048)


_CAPTURE = "verl_r3_first_three"


_UPDATE_CAPTURE = "verl_actor_update"


def nsys_worker_options(ranks, world_size, checkpoint_dir, *, full_update=False):
    """Use absolute paths so Ray's Nsight plugin writes directly to shared storage."""
    if any(not isinstance(rank, int) or not 0 <= rank < world_size for rank in ranks):
        raise ValueError(f"Invalid Actor ranks {ranks} for world size {world_size}")
    directory = Path(checkpoint_dir).absolute().parent / "nsys"
    directory.mkdir(parents=True, exist_ok=True)
    options = {
        "t": "cuda,nvtx,osrt",
        "sample": "none",
        "cpuctxsw": "none",
        "capture-range": "nvtx",
        "nvtx-capture": _UPDATE_CAPTURE if full_update else _CAPTURE,
        "env-var": "NSYS_NVTX_PROFILER_REGISTER_ONLY=0",
        "capture-range-end": "stop",
        "kill": "none",
    }
    return {
        "nsight_by_rank": {rank: {**options, "o": str(directory / f"actor_rank{rank}_%p")} for rank in ranks},
        "worker_env": (
            {"VERL_ACTOR_NSYS_RANKS": ",".join(map(str, ranks)), "VERL_GRAD_TRACE": "1"}
            if full_update
            else {"VERL_R3_PROFILE": "1", "VERL_R3_NSYS_RANKS": ",".join(map(str, ranks))}
        ),
    }


@contextmanager
def capture_actor_update(label):
    """Open the Ray Nsight window only on the selected update and ranks."""
    if not label or str(torch.distributed.get_rank()) not in os.getenv("VERL_ACTOR_NSYS_RANKS", "").split(","):
        yield
        return

    from verl.utils.megatron.grad_finalize import trace_cuda_tail

    prefix = f"[actor_nsys] {label} rank={torch.distributed.get_rank()}"
    print(f"{prefix} begin", flush=True)
    with (
        torch.cuda.nvtx.range(_UPDATE_CAPTURE),
        torch.cuda.nvtx.range(label),
        torch.autograd.profiler.emit_nvtx(record_shapes=False),
        trace_cuda_tail(),
    ):
        yield
    print(f"{prefix} ended", flush=True)


@contextmanager
def _capture_first_three(forward_step, prefix):
    # In the non-interleaved PP=1 schedule the next forward starts after backward.
    # Keep the window open across that gap, including the final backward on short batches.
    window = ExitStack()
    micro = ExitStack()
    index = 0

    def traced(*args, **kwargs):
        nonlocal index
        micro.close()
        if index >= 3:
            window.close()
            return forward_step(*args, **kwargs)
        if index == 0:
            print(f"[r3_nsys] {prefix} capture begin", flush=True)
            window.callback(print, f"[r3_nsys] {prefix} capture ended", flush=True)
            window.enter_context(torch.cuda.nvtx.range(_CAPTURE))
            # Correlate backward nodes with their forward ops. PyTorch synchronizes
            # at entry/exit, so limit this to the selected ranks and this one window.
            if torch.cuda.is_initialized():
                window.enter_context(torch.autograd.profiler.emit_nvtx(record_shapes=False))
        micro.enter_context(torch.cuda.nvtx.range(f"{prefix} micro={index}"))
        index += 1
        with torch.cuda.nvtx.range("forward"):
            output, loss_fn = forward_step(*args, **kwargs)

        def loss(*args, **kwargs):
            with torch.cuda.nvtx.range("loss"):
                result = loss_fn(*args, **kwargs)
            micro.enter_context(torch.cuda.nvtx.range("after_loss (backward and waits)"))
            return result

        return output, loss

    with window, micro:
        yield traced


def _stamp():
    event = None
    if torch.cuda.is_initialized() and not torch.cuda.is_current_stream_capturing():
        event = torch.cuda.Event(enable_timing=True)
        event.record()
    return time.monotonic(), event


def _report_ready():
    while _pending:
        label, start, forward, end = _pending[0]
        if not end.query():
            break
        print(
            f"[r3_profile] {label} cuda_forward_ms={start.elapsed_time(forward):.2f} "
            f"cuda_tail_ms={forward.elapsed_time(end):.2f}",
            flush=True,
        )
        _pending.popleft()


@contextmanager
def profile_schedule(engine, forward_step, label, forward_only, ep_rank):
    """Measure forward and the interval until the next forward (loss/backward/finalization)."""
    from verl.utils.megatron.grad_finalize import capturing_update

    if capturing_update():
        index = 0

        def mark_forward(*args, **kwargs):
            nonlocal index
            current = index
            index += 1
            with torch.cuda.nvtx.range(f"forward micro={current}"):
                return forward_step(*args, **kwargs)

        yield mark_forward
        return

    if not label or os.getenv("VERL_R3_PROFILE") != "1" or engine.tf_config.pipeline_model_parallel_size != 1:
        yield forward_step
        return

    _report_ready()
    prefix = (
        f"{label} host={socket.gethostname()} rank={torch.distributed.get_rank()} "
        f"dp={engine.get_data_parallel_rank()} ep={ep_rank} forward_only={forward_only}"
    )
    current = None
    expert_rows = []
    index = 0

    def count_experts(module, args):
        # Dispatched activations count local expert assignments, including any
        # capacity padding. Only count original forwards, never recomputation.
        if current is None:
            expert_rows.append(args[0].shape[0])

    def finish(end):
        if current is None:
            return
        name, start, forward = current
        print(
            f"[r3_profile] {datetime.now().isoformat(timespec='milliseconds')} {name} "
            f"cpu_forward_ms={(forward[0] - start[0]) * 1000:.2f} "
            f"cpu_tail_ms={(end[0] - forward[0]) * 1000:.2f} expert_calls={len(expert_rows)} "
            f"expert_rows={sum(expert_rows)} max_layer_rows={max(expert_rows, default=0)}",
            flush=True,
        )
        if all(stamp[1] is not None for stamp in (start, forward, end)):
            _pending.append((name, start[1], forward[1], end[1]))
            _report_ready()

    def traced(iterator, *args, **kwargs):
        nonlocal current, index
        finish(_stamp())
        current = None
        expert_rows.clear()
        batch = next(iterator)
        ids = batch["input_ids"]
        lengths = ids.offsets().diff().tolist() if ids.is_nested else [ids.shape[-1]] * len(ids)
        name = f"{prefix} micro={index}"
        print(
            f"[r3_profile] {datetime.now().isoformat(timespec='milliseconds')} {name} begin "
            f"lengths={lengths} sum_len_sq={sum(n * n for n in lengths)}",
            flush=True,
        )
        start = _stamp()
        result = forward_step(iter((batch,)), *args, **kwargs)
        current = name, start, _stamp()
        print(f"[r3_profile] {datetime.now().isoformat(timespec='milliseconds')} {name} forward_returned", flush=True)
        index += 1
        return result

    with ExitStack() as stack:
        for chunk in engine.module:
            for name, module in chunk.named_modules():
                if name == "mlp.experts" or name.endswith(".mlp.experts"):
                    stack.callback(module.register_forward_pre_hook(count_experts).remove)
        selected = os.getenv("VERL_R3_NSYS_RANKS", "").split(",")
        capture = not forward_only and label == "step=1 local=0" and str(torch.distributed.get_rank()) in selected
        scheduled = stack.enter_context(_capture_first_three(traced, prefix)) if capture else traced
        yield scheduled
        finish(_stamp())
