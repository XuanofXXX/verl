"""Summarize real rollout waits and V1 sample wait times from one training job."""

import argparse
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path


def distribution(values):
    if not values:
        return {"n": 0}
    values = sorted(values)

    def percentile(q):
        i = (len(values) - 1) * q
        j = int(i)
        return round(values[j] + (values[min(j + 1, len(values) - 1)] - values[j]) * (i - j), 3)

    return dict(n=len(values), median_s=percentile(0.5), p95_s=percentile(0.95), max_s=round(values[-1], 3))


def summarize(run, capacity):
    trials = run / "trials"
    pool = trials / ".template-pool"
    builds, leases = [], []
    for line in (pool / "pool.log").read_text().splitlines():
        if m := re.search(r"INFO built task=(\S+) seconds=([\d.]+)", line):
            builds.append(float(m[2]))
        if m := re.search(r"INFO leased task=(\S+) wait_seconds=([\d.]+) arrival=(\w+) origin=(\w+)", line):
            wait = float(m[2])
            end = datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f").timestamp()
            leases.append((end - wait, m[1], wait, m[3], m[4]))
    leases.sort()
    seen, first = set(), []
    for row in leases:
        if row[1] not in seen:
            seen.add(row[1])
            first.append(row)

    def stats(rows):
        return dict(
            ready_from_prefetch=sum(r[3:] == ("ready", "prefetch") for r in rows),
            arrivals=dict(Counter(r[3] for r in rows)),
            wait=distribution([r[2] for r in rows]),
            waited_over_1s=sum(r[2] > 1 for r in rows),
        )

    timing = [json.loads(p.read_text()) for p in trials.glob("*/pool_timing.json")]
    actor_wait = {}
    for rank_log in run.glob("log_rank0.log"):
        with rank_log.open(errors="replace") as log:
            for line in log:
                m = re.search(r"\[local_batch\] step=(\d+) trigger=(\d+) target_groups=\d+ sample_s=([\d.]+)", line)
                if m:
                    actor_wait[f"{m[1]}/{m[2]}"] = float(m[3])
    return dict(
        all_rollouts=stats(leases),
        first_request_per_task=stats(first),
        first_tasks=stats(first[:capacity]),
        later_tasks=stats(first[capacity:]),
        client_template_wait=distribution([t["template_wait_s"] for t in timing]),
        sandbox_setup=distribution([t["sandbox_setup_s"] for t in timing]),
        builds=distribution(builds),
        actor_sample_wait_seconds=actor_wait,
        still_owned=len(list(pool.glob("*/owned.json"))),
        retirements=len(list(pool.glob("*/retired.json"))),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--capacity", type=int, default=16)
    args = parser.parse_args()
    print(json.dumps(summarize(args.run, args.capacity), indent=2))
