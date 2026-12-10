"""CPU-only dispatch and file-cache smoke test. Run as a standalone process on Linux."""

import json
import multiprocessing as mp
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def check(root):
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        FLA_CACHE_MODE="full",
        FLA_CONFIG_DIR=str(Path(__file__).resolve().parent / "config"),
        TRITON_CACHE_DIR=root,
        OMP_NUM_THREADS="1",
    )
    import torch
    import triton.runtime.autotuner as runtime
    from fla.modules.conv.triton.kernels import causal_conv1d_bwd_kernel
    from fla.ops.utils import cache
    from triton.backends.compiler import GPUTarget

    tuner = causal_conv1d_bwd_kernel
    while not isinstance(tuner, cache.CachedAutotuner):
        tuner = tuner.fn
    tuner.fn.run = lambda *args, **kw: (kw["BD"], kw["num_warps"])
    bf = torch.empty(0, dtype=torch.bfloat16)
    with patch.object(tuner, "_bench", side_effect=AssertionError("unexpected tuning")):
        for mode in (cache.FlaCacheMode.DEFAULT, cache.FlaCacheMode.FULL):
            cache.FLA_CACHE_MODE = mode
            tuner.cache.clear()
            for dtype in (torch.int32, torch.int64):
                idx = torch.empty(0, dtype=dtype)
                for nb in (9, 12, 14):
                    for state in (None, bf):
                        result = tuner.run(
                            x=bf,
                            y=bf,
                            weight=bf,
                            initial_state=state,
                            dht=None,
                            dy=bf,
                            dx=bf,
                            dw=torch.empty(0),
                            db=None,
                            cu_seqlens=idx,
                            chunk_indices=idx,
                            D=4096,
                            W=4,
                            NB=nb,
                        )
                        split = mode is cache.FlaCacheMode.FULL and state is not None
                        assert result == ((16, 4) if split else (32, 4))
    print("24 dispatch checks passed", flush=True)

    # Keep the installed Triton disk lookup and writer. Simulate different benchmark
    # winners and force all cold readers to reach the benchmark before any can publish.
    cache.FLA_CACHE_MODE = cache.FlaCacheMode.DISABLED
    runtime.driver = SimpleNamespace(active=SimpleNamespace(get_current_target=lambda: GPUTarget("cuda", 80, 32)))
    ctx = mp.get_context("fork")
    barrier = ctx.Barrier(8)

    def worker(index, cold):
        tuner.cache.clear()
        calls = 0

        def bench(*args, config, **kwargs):
            nonlocal calls
            assert cold
            if not calls:
                barrier.wait(timeout=30)
            calls += 1
            winner = config.num_warps == 4 and config.kwargs["BD"] == (16 if index % 2 else 32)
            return [1.0 if winner else 2.0] * 3

        tuner._bench = bench
        choice = tuner.run(D=4096, W=4, NB=23)
        assert calls == (16 if cold else 0)
        print(index, calls, choice, flush=True)

    for cold in (True, False):
        workers = [ctx.Process(target=worker, args=(i, cold)) for i in range(8)]
        for process in workers:
            process.start()
        for process in workers:
            process.join()
        assert all(process.exitcode == 0 for process in workers)
        files = list(Path(root).rglob("*.autotune.json"))
        assert len(files) == 1 and len(json.loads(files[0].read_text())["configs_timings"]) == 16


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as scratch:
        check(scratch)
