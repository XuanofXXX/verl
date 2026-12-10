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

"""Megatron gradient finalization and optional per-rank diagnostics."""

import os
import time
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from datetime import datetime
from functools import wraps

import torch
import torch.distributed as dist


def tracing_enabled():
    # The HOPE debug launcher already propagates NCCL_DEBUG to every Ray worker.
    return os.getenv("VERL_GRAD_TRACE", "1" if os.getenv("NCCL_DEBUG", "").upper() == "INFO" else "0") == "1"


def _log(message):
    timestamp = datetime.now().isoformat(timespec="milliseconds")
    print(f"[grad_trace] {timestamp} rank={dist.get_rank()} {message}", flush=True)


_timeline = ContextVar("actor_cuda_timeline", default=None)


def capturing_update():
    return _timeline.get() is not None


def trace_update_stage(name):
    """Limit the extra per-stage logs to the selected update."""
    return trace_stage(name) if capturing_update() else nullcontext()


@contextmanager
def trace_cuda_tail():
    """Compare host returns to current-stream completion without fencing each stage."""
    origin = torch.cuda.Event(enable_timing=True)
    origin.record()
    origin.synchronize()
    start = time.monotonic()
    points = []
    token = _timeline.set(points)
    try:
        yield
        for name, returned, event in points:
            event.synchronize()
            # Approximate queue delay, including waits on other streams.
            lag = origin.elapsed_time(event) / 1000 - (returned - start)
            _log(f"{name} stream_tail_s={max(0.0, lag):.4f}")
    finally:
        _timeline.reset(token)


@contextmanager
def trace_stage(name):
    timeline = _timeline.get()
    if timeline is None and not tracing_enabled():
        yield
        return

    start = time.monotonic()
    _log(f"{name} begin")
    with torch.cuda.nvtx.range(name) if timeline is not None else nullcontext():
        yield
    if timeline is not None:
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        timeline.append((name, time.monotonic(), event))
    _log(f"{name} returned elapsed={time.monotonic() - start:.3f}s")
    if torch.cuda.is_initialized() and not torch.cuda.is_current_stream_capturing():
        stream = torch.cuda.current_stream()
        # Avoid changing stream ordering in normal diagnostics. Explicit waits
        # are useful only when isolating work queued before the next collective.
        if os.getenv("VERL_GRAD_TRACE_SYNC") == "1":
            _log(f"{name} stream_wait begin")
            stream.synchronize()
            _log(f"{name} stream_wait done elapsed={time.monotonic() - start:.3f}s")
        else:
            _log(f"{name} current_stream_ready={stream.query()}")


def trace_finish_grad_sync(finish):
    @wraps(finish)
    def traced(*args, **kwargs):
        with trace_stage("finish_grad_sync"):
            return finish(*args, **kwargs)

    return traced


def finalize_model_grads(model, num_tokens=None, pg_collection=None, **kwargs):
    """Keep MCore's gradient reductions, skipping the singleton PP token broadcast."""
    from megatron.core import parallel_state
    from megatron.core.distributed import finalize_model_grads as mcore_finalize

    if pg_collection is not None:
        kwargs["pg_collection"] = pg_collection
    if num_tokens is None:
        with trace_stage("finalize_without_tokens"):
            return mcore_finalize(model, num_tokens=None, **kwargs)

    pp = pg_collection.pp if pg_collection is not None else parallel_state.get_pipeline_model_parallel_group()
    if isinstance(pp, list) or dist.get_world_size(pp) != 1:
        with trace_stage("finalize_with_pp_broadcast"):
            return mcore_finalize(model, num_tokens=num_tokens, **kwargs)

    # Passing None suppresses only MCore's final token normalization block.
    # Reproduce its DP+CP reduction and device-side scaling below, including
    # the zero-token clamp. PP=1 already has the last stage's token count.
    with trace_stage("finalize_grads pp=1 skip_token_broadcast"):
        mcore_finalize(model, num_tokens=None, **kwargs)
    dp_cp = (
        pg_collection.dp_cp
        if pg_collection is not None
        else parallel_state.get_data_parallel_group(with_context_parallel=True)
    )
    with trace_stage("token_all_reduce_dp_cp"):
        dist.all_reduce(num_tokens, group=dp_cp)
    with trace_stage("scale_gradients"):
        scaling = 1.0 / torch.clamp(num_tokens, min=1)
        for chunk in model:
            chunk.scale_gradients(scaling)
