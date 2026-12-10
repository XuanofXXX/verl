"""Select a Qwen3.5 TP2 convolution backward default from exported A100 Nsight SQLite reports."""

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

KERNEL = "causal_conv1d_bwd_kernel"
CANDIDATES = [(bd, warps) for bd in (16, 32, 64, 128) for warps in (4, 8, 16, 32)]


def samples(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    ranges = db.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE text LIKE 'CausalConv1dFunctionCPBackward%' "
        "AND end-start>1000000000 ORDER BY start"
    ).fetchall()
    for index, (start, end) in enumerate(ranges):
        times = defaultdict(list)
        grids = set()
        resources = set()
        for gx, gy, gz, bx, by, bz, ns, regs, shared in db.execute(
            "SELECT gridX,gridY,gridZ,blockX,blockY,blockZ,end-start,registersPerThread,sharedMemoryExecuted "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "JOIN StringIds ON shortName=id WHERE value=? AND start BETWEEN ? AND ?",
            (KERNEL, start, end),
        ):
            if gz != 1 or by != 1 or bz != 1 or 4096 % gx or bx % 32:
                raise ValueError("Unexpected launch geometry")
            grids.add(gy)
            if gx == 128 and bx == 128:
                resources.add((regs, shared))
            times[4096 // gx, bx // 32].append(ns / 1000)
        if set(times) != set(CANDIDATES) or len(grids) != 1:
            raise ValueError(f"Incomplete or mixed sweep in {path}, range {index}")
        # These two fingerprints are specific to this capture and compiler.
        if len(resources) != 1:
            raise ValueError("Ambiguous specialization")
        regs, shared = resources.pop()
        variant = {(110, 16384): "light", (186, 65536): "heavy"}[regs, shared]
        yield (path.stem, index, grids.pop(), variant), times
    db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [(case, times) for path in args.reports for case, times in samples(path)]
    if not rows:
        raise ValueError("No complete sweeps")
    args.out.mkdir(parents=True, exist_ok=True)
    ratios = defaultdict(list)
    with (args.out / "sweeps.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            ["report", "range", "grid_y", "variant", "BD", "warps", "launches", "median_us", "relative_time"]
        )
        for case, times in rows:
            best = min(map(median, times.values()))
            for cfg in CANDIDATES:
                us = median(times[cfg])
                ratios[cfg].append(us / best)
                writer.writerow([*case, *cfg, len(times[cfg]), round(us, 4), round(us / best, 7)])
    # Give each rank and range equal weight regardless of benchmark repetition count.
    ranked = sorted(ratios, key=lambda k: (mean(ratios[k]), max(ratios[k])))
    for cfg in ranked:
        r = ratios[cfg]
        print(cfg, f"mean={mean(r):.4f} median={median(r):.4f} worst={max(r):.4f}")
    bd, warps = ranked[0]
    config = {
        "kernel_name": KERNEL,
        "triton_version": "3.7.1",
        "default_config": {"kwargs": {"BD": bd}, "num_warps": warps, "num_stages": 3, "num_ctas": 1},
    }
    # DEFAULT ignores entries. FULL matches dtype signatures before falling back
    # to the same default. Numeric key fields are wildcards for FLA fuzzy lookup.
    entries = {}
    for variant in ("light", "heavy"):
        indices = [i for i, (case, _) in enumerate(rows) if case[-1] == variant]
        if not indices:
            raise ValueError("Need both specializations")
        chosen = min(ranked, key=lambda k: mean(ratios[k][i] for i in indices))
        print(variant, chosen)
        if chosen == ranked[0]:
            continue
        # CP non-first adds a BF16 initial_state to x, y, weight, dy, dx.
        # The key below is a matching template, not a recorded NB.
        for dtype in ("torch.int32", "torch.int64"):
            key = [4096, 4, 9] + ["torch.bfloat16"] * (6 if variant == "heavy" else 5)
            key += ["torch.float32", dtype, dtype]
            encoded = json.dumps(key, separators=(",", ":")).encode()
            digest = hashlib.md5(encoded, usedforsecurity=False).hexdigest()
            entry = dict(config["default_config"], kwargs={"BD": chosen[0]}, num_warps=chosen[1])
            entries[digest] = {"autotune_key": key, "config": entry}
    config["autotune_entries"] = entries
    folder = args.out / "config"
    folder.mkdir(exist_ok=True)
    (folder / f"{KERNEL}.json").write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
