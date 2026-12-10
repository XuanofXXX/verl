"""Opt-in V1 Actor timing for Ray workers.

Set ray.init runtime_env.worker_process_setup_hook to
scripts.analysis.profile_v1_actor.install and ACTOR_TIMING_DIR to a shared
job-specific directory. Each rank records nested CUDA spans and sampled host
stacks. Update five also profiles one training microbatch on ranks 0, 8 and 16.
"""

import collections
import functools
import json
import os
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

_fetch = 0.0
_number = 0
_installed = False


def install():
    global _installed
    if _installed:
        return
    _installed = True
    from wrapt import register_post_import_hook

    register_post_import_hook(watch_fetch, "verl.utils.transferqueue_utils")
    register_post_import_hook(watch_worker, "verl.workers.engine_workers")


def watch_fetch(module):
    fn = module._meta_to_realdata

    @functools.wraps(fn)
    def get(*a, **kw):
        global _fetch
        s = time.perf_counter()
        result = fn(*a, **kw)
        _fetch = time.perf_counter() - s
        return result

    module._meta_to_realdata = get


def sample(thread_id, done, counts):
    while not done.wait(0.1):
        f = sys._current_frames().get(thread_id)
        frames = []
        while f is not None and len(frames) < 14:
            if f.f_code.co_filename != __file__:
                frames.append(f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}:{f.f_code.co_name}")
            f = f.f_back
        counts[" <- ".join(frames)] += 1


def watch_worker(module):
    print(f"[actor-timing] installed pid={os.getpid()} output={os.environ.get('ACTOR_TIMING_DIR')}", flush=True)
    fn = module.TrainingWorker.train_mini_batch

    @functools.wraps(fn)
    def train(worker, *a, **kw):
        import megatron.core.pipeline_parallel.schedules as sched
        import torch
        import torch.distributed as dist
        from megatron.core.tensor_parallel.random import CheckpointFunction
        from megatron.core.transformer.moe import fused_a2a as ep
        from triton.runtime.autotuner import Autotuner
        from triton.runtime.jit import JITFunction

        from verl.utils import tensordict_utils as tu
        from verl.utils.kernel import kernels as K
        from verl.utils.kernel.linear_cross_entropy import LinearCrossEntropy as L
        from verl.workers.engine.megatron import transformer_impl as impl

        global _number
        _number += 1
        rank = dist.get_rank()
        dest = Path(os.environ["ACTOR_TIMING_DIR"])
        dest.mkdir(parents=True, exist_ok=True)
        prefix = dest / f"update{_number:02d}.rank{rank}"
        counts = collections.Counter()
        done = threading.Event()
        sampler = threading.Thread(target=sample, args=(threading.get_ident(), done, counts), daemon=True)
        events = []
        compile_calls = []
        slow_calls = []
        phase = "setup"
        micro = 0

        def time_compile(fn, kind):
            @functools.wraps(fn)
            def inner(obj, *args, **kwargs):
                name = getattr(getattr(obj, "fn", None), "__name__", type(obj).__name__)
                begin = time.perf_counter()
                try:
                    return fn(obj, *args, **kwargs)
                finally:
                    compile_calls.append((kind, name, phase, micro, begin - update_start, time.perf_counter() - begin))

            return inner

        native = False
        shapes = []
        prof = None
        tracing = False

        def timed(fn, label):
            @functools.wraps(fn)
            def call(*args, **kwargs):
                nonlocal native, prof, tracing, phase, micro
                prev = native
                tag = ("native_" if native else "") + label
                previous_phase = phase
                if tag == "fwd":
                    micro += 1
                if label in ("fwd", "bwd", "sample", "opt", "engine"):
                    phase = tag
                if label == "sample":
                    native = True
                if label == "head":
                    shapes.append([tag, list(args[1].shape)])
                if tag == "fwd" and _number == 5 and rank in (0, 8, 16) and prof is None:
                    prof = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                    )
                    try:
                        prof.start()
                        tracing = True
                    except RuntimeError as exc:
                        record["profile_error"] = str(exc)
                        prof = False
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                begin = time.perf_counter()
                try:
                    return fn(*args, **kwargs)
                finally:
                    elapsed = time.perf_counter() - begin
                    end.record()
                    events.append((tag, start, end, elapsed))
                    if elapsed >= 0.25:
                        slow_calls.append((tag, phase, micro, begin - update_start, elapsed))
                    phase = previous_phase
                    native = prev
                    if tracing and tag == "bwd":
                        try:
                            prof.stop()
                        except RuntimeError as exc:
                            record["profile_error"] = str(exc)
                            prof = False
                        tracing = False

            return call

        eng = worker.engine
        record = dict(
            rank=rank,
            update=_number,
            fetch_s=_fetch,
            dp=eng.get_data_parallel_rank(),
            source=impl.__file__,
            kernel=str(K.efficient_entropy_kernel_general_mainloop.configs[0]),
            deterministic=torch.are_deterministic_algorithms_enabled(),
        )
        Path(str(prefix) + ".start").write_text(json.dumps(record))
        with ExitStack() as stack:
            for obj, key, label in [
                (sched, "forward_step", "fwd"),
                (sched, "backward_step", "bwd"),
                (eng, "optimizer_step", "opt"),
                (eng, "forward_backward_batch", "engine"),
                (worker, "_infer_sampled_native", "sample"),
                (impl, "prepare_micro_batches", "pack"),
                (impl, "set_router_replay_data", "set_routes"),
                (tu.LazyTensorDictBatches, "__getitem__", "slice"),
            ]:
                stack.enter_context(patch.object(obj, key, timed(getattr(obj, key), label)))
            for obj, key, label in [
                (L, "forward", "head"),
                (L, "backward", "head_bw"),
                (CheckpointFunction, "backward", "checkpoint_bw"),
                (ep.FusedDispatch, "forward", "dispatch"),
                (ep.FusedDispatch, "backward", "dispatch_bw"),
                (ep.FusedCombine, "forward", "combine"),
                (ep.FusedCombine, "backward", "combine_bw"),
            ]:
                stack.enter_context(patch.object(obj, key, staticmethod(timed(getattr(obj, key), label))))
            # These are nested host intervals. JIT misses include loading existing disk cache entries.
            for obj, key, kind in [(JITFunction, "_do_compile", "jit_miss"), (Autotuner, "_bench", "autotune")]:
                if hasattr(obj, key):
                    stack.enter_context(patch.object(obj, key, time_compile(getattr(obj, key), kind)))
            sampler.start()
            try:
                record["start_epoch_s"] = time.time()
                update_start = time.perf_counter()
                result = fn(worker, *a, **kw)
                torch.cuda.synchronize()
                record["wall"] = time.perf_counter() - update_start
            finally:
                done.set()
                sampler.join()
        groups = collections.defaultdict(list)
        for tag, t0, t1, host in events:
            groups[tag].append((t0.elapsed_time(t1) / 1000, host))
        record.update(
            compile_calls=compile_calls,
            slow_calls=slow_calls,
            shapes=shapes,
            stacks=counts.most_common(60),
            profiled=bool(prof),
            stages={
                k: dict(
                    n=len(v),
                    gpu=sum(g for g, h in v),
                    host=sum(h for g, h in v),
                    slowest=sorted(v, reverse=True)[:10],
                    sequence=v if len(v) < 64 else [],
                )
                for k, v in groups.items()
            },
        )
        Path(str(prefix) + ".json").write_text(json.dumps(record, indent=1))
        if prof:
            try:
                prof.export_chrome_trace(str(prefix) + ".json.gz")
            except (RuntimeError, OSError) as exc:
                print(f"[actor-timing] trace export failed on rank {rank}: {exc}", flush=True)
        return result

    module.TrainingWorker.train_mini_batch = train
