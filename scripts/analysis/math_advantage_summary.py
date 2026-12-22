"""Compare matched GRPO groups recovered by math_advantage_snapshots.py."""

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

RUNS = {"1212_215552": "Native", "1213_183339": "R2", "1212_215509": "R2.5", "1212_215734": "R3"}


def summarize(files):
    rows = []
    for file in files:
        step = int(file.stem.split("_")[-1])
        groups = collections.defaultdict(list)
        for row in json.loads(file.read_text()):
            groups[row["uid"].rsplit("_", 2)[0]].append(row)
        for group in groups.values():
            a, h, n, h2, lag, worst, replay = np.array(
                [[i["a"], i["h"], i["n"], i["h2"], i["lag"], i["worst"], i.get("replay", i["h"])] for i in group]
            ).T
            active = bool(a.any())
            rows.append(
                dict(
                    step=step,
                    active=active,
                    lag=lag.mean(),
                    worst=worst.mean(),
                    pg=np.mean(a * h),
                    ratio_pg=np.mean(a * [r["ratio_delta"] for r in group]),
                    pos_group_h=h[a > 0].mean() if active else 0.0,
                    neg_group_h=h[a < 0].mean() if active else 0.0,
                    replay_pg=np.mean(a * replay),
                    n=n.sum(),
                    ah=np.dot(a * h, n),
                    common=h.mean() * np.dot(a, n),
                    h2=np.dot(h2, n),
                    pos_n=n[a > 0].sum(),
                    neg_n=n[a < 0].sum(),
                    pos_h=h[a > 0].sum(),
                    neg_h=h[a < 0].sum(),
                    pos=(a > 0).sum(),
                    neg=(a < 0).sum(),
                )
            )
    return rows


def report(rows):
    # Resample checkpoint steps to preserve within-step dependence.
    active = [r for r in rows if r["active"]]
    if not active:
        return dict(groups=len(rows), active=0)
    x = {k: np.array([r[k] for r in active]) for k in active[0]}
    n = sum(r["n"] for r in rows)
    pg = x["pg"] * 1e6
    steps, idx = np.unique(x["step"], return_inverse=True)
    sample = np.random.default_rng(42).integers(len(steps), size=(10000, len(steps)))
    boot = np.bincount(idx, weights=pg)[sample].sum(1) / np.bincount(idx)[sample].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5]) if len(steps) > 1 else (None, None)
    return dict(
        groups=len(rows),
        active=len(pg),
        lag=np.mean([r["lag"] for r in rows]),
        worst=np.mean([r["worst"] for r in rows]),
        h_rms=np.sqrt(sum(r["h2"] for r in rows) / n),
        token_ah=sum(r["ah"] for r in rows) / n * 1e6,
        common=sum(r["common"] for r in rows) / n * 1e6,
        pg=pg.mean(),
        ratio_pg=x["ratio_pg"].mean() * 1e6,
        pos_group_h=x["pos_group_h"].mean() * 1e6,
        neg_group_h=x["neg_group_h"].mean() * 1e6,
        median=np.median(pg),
        lo=lo,
        hi=hi,
        positive=(pg > 0).mean(),
        replay=x["replay_pg"].mean() * 1e6,
        pos_h=x["pos_h"].sum() / x["pos"].sum() * 1e6,
        neg_h=x["neg_h"].sum() / x["neg"].sum() * 1e6,
        pos_len=x["pos_n"].sum() / x["pos"].sum(),
        neg_len=x["neg_n"].sum() / x["neg"].sum(),
        lag_pg=np.corrcoef(x["lag"], pg)[0, 1] if np.ptp(x["lag"]) and np.ptp(pg) else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    results = []
    for run, name in RUNS.items():
        files = sorted(args.cache.glob(run + "_*.json"))
        rows = summarize(files)
        assert len(files) == 15 and len(rows) == 240, name
        intervals = {
            "all": rows,
            "early": [r for r in rows if r["step"] <= 180],
            "transition": [r for r in rows if 180 < r["step"] <= 220],
            "late": [r for r in rows if r["step"] >= 240],
            "late_no300": [r for r in rows if 240 <= r["step"] < 300],
            "ge5_no220": [r for r in rows if r["step"] != 220 and r["lag"] >= 5],
            "lt2": [r for r in rows if r["lag"] < 2],
            "2_to_lt5": [r for r in rows if 2 <= r["lag"] < 5],
            "ge5": [r for r in rows if r["lag"] >= 5],
        }
        for step in range(20, 301, 20):
            intervals[str(step)] = [r for r in rows if r["step"] == step]
        for window, subset in intervals.items():
            if subset:
                results.append(dict(run=name, window=window, **report(subset)))
    with args.csv.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
