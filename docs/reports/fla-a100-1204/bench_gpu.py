"""Run on one visible A100 with a private TRITON_CACHE_DIR. Repeat in a fresh process to measure reuse."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--first", choices=("full", "disabled"), default="full")
    parser.add_argument("--cache-dir", type=Path, help="Override only the Triton cache after Python startup")
    args = parser.parse_args()
    if args.cache_dir:
        os.environ["TRITON_CACHE_DIR"] = str(args.cache_dir.resolve())
    os.environ["FLA_CONFIG_DIR"] = str(Path(__file__).resolve().parent / "config")
    os.environ["FLA_CACHE_MODE"] = args.first

    import torch
    from fla.modules.conv.triton.kernels import causal_conv1d_bwd_kernel
    from fla.modules.conv.triton.ops import causal_conv1d_bwd
    from fla.ops.utils import cache

    tuner = causal_conv1d_bwd_kernel
    while not isinstance(tuner, cache.CachedAutotuner):
        tuner = tuner.fn
    torch.manual_seed(20261204)
    n = args.tokens
    kwargs = {"device": "cuda", "dtype": torch.bfloat16}
    x = torch.randn(1, n, 4096, **kwargs)
    dy = torch.randn_like(x)
    weight = torch.randn(4096, 4, **kwargs)
    cu = torch.tensor([0, n // 3 + 11, n], dtype=torch.int32, device="cuda")
    launch = tuner.fn.run
    for state in (None, torch.randn(2, 4096, 4, **kwargs)):

        def call(state=state):
            return causal_conv1d_bwd(
                x=x,
                dy=dy,
                dht=None,
                weight=weight,
                initial_state=state,
                activation="silu",
                cu_seqlens=cu,
                BT=64,
            )

        reference = None
        for mode in dict.fromkeys([args.first, "disabled", "full", "default"]):
            cache.FLA_CACHE_MODE = cache.FlaCacheMode(mode)
            tuner.cache.clear()
            tuner.fn.run = launch
            tuner.bench_time = 0
            torch.cuda.synchronize()
            start = time.perf_counter()
            outputs = call()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            cfg = tuner.best_config
            if reference is None:
                reference = outputs
            errors = []
            relative = []
            for got, ref in zip(outputs, reference, strict=True):
                if ref is None:
                    assert got is None
                    continue
                assert torch.isfinite(got).all()
                errors.append((got.float() - ref.float()).abs().max().item())
                relative.append(((got.float() - ref.float()).norm() / ref.float().norm()).item())
            if mode != "disabled":
                assert tuner.bench_time == 0
                assert cfg.kwargs["BD"] == (16 if mode == "full" and state is not None else 32)
            events = []

            def timed_launch(*a, events=events, **kw):
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
                result = launch(*a, **kw)
                end.record()
                events.append((begin, end))
                return result

            tuner.fn.run = timed_launch
            for _ in range(45):
                call()
            torch.cuda.synchronize()
            assert len(events) == 45
            kernel_ms = statistics.median(a.elapsed_time(b) for a, b in events[5:])
            tuner.fn.run = launch
            pairs = []
            for _ in range(45):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record()
                call()
                b.record()
                pairs.append((a, b))
            torch.cuda.synchronize()
            wrapper_ms = statistics.median(a.elapsed_time(b) for a, b in pairs[5:])
            print(
                json.dumps(
                    dict(
                        tokens=n,
                        state=state is not None,
                        mode=mode,
                        first=args.first,
                        bd=cfg.kwargs["BD"],
                        warps=cfg.num_warps,
                        first_s=elapsed,
                        tune_s=tuner.bench_time,
                        kernel_ms=kernel_ms,
                        wrapper_ms=wrapper_ms,
                        max_abs=errors,
                        relative_l2=relative,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
