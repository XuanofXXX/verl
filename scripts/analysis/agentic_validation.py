"""Collect V1 Terminal-Bench validation metrics from rank zero logs for a set of AFO jobs."""

import argparse
import csv
import re
import time
from pathlib import Path

METRICS = {
    "pass@1": "acc/pass@1",
    "pass@2": "acc/pass@2",
    "episode_timeout_rate": "episode_timeout_rate",
    "verifier_timeout_rate": "verifier_timeout_rate",
    "valid_return_rate": "valid_return_rate",
}
PATTERN = re.compile(
    r"val-(?:core|aux)/terminal_bench_2/("
    + "|".join(map(re.escape, METRICS.values()))
    + r""")['"]?:\s*(?:np\.float(?:32|64)\()?([0-9.eE+-]+)"""
)


def collect(root, job_id):
    logs = list(root.glob(f"*_{job_id}/log_rank0.log"))
    if not logs:
        return {"state": "awaiting_log"}
    log = max(logs, key=lambda p: p.stat().st_mtime)
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 2_000_000))
        text = stream.read().decode(errors="replace")
    values = dict(PATTERN.findall(text))
    metrics = {name: float(values[key]) for name, key in METRICS.items() if key in values}
    state = "complete" if len(metrics) == len(METRICS) else "awaiting_metrics"
    if state != "complete" and ("Error executing job with overrides" in text or "Job failed" in text):
        state = "check_log"
    return {"state": state, **metrics, "log": str(log)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("jobs", nargs="+", help="label=app_id")
    parser.add_argument("--root", type=Path, default=Path("output"))
    parser.add_argument("--watch-hours", type=float, default=0)
    args = parser.parse_args()
    jobs = dict(job.split("=", 1) for job in args.jobs)
    end = time.monotonic() + args.watch_hours * 3600
    while True:
        rows = [dict(model=name, job_id=job, **collect(args.root, job)) for name, job in jobs.items()]
        tmp = args.output.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["model", "job_id", "state", *METRICS, "log"])
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(args.output)
        if all(row["state"] == "complete" for row in rows) or time.monotonic() >= end:
            return
        time.sleep(120)


if __name__ == "__main__":
    main()
