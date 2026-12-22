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

"""Rebuild pre-filter metrics from binary Agentic rollouts and local W&B tables.

Run from the repo root with python -m scripts.analysis.agentic_raw_rollout LOG_DIR > raw.csv.
Requires binary reward == accuracy and a fixed number of trajectories per prompt.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from verl.trainer.ppo.raw_rollout import group_counts, raw_rollout_metrics


def filtered_groups(log_dir):
    groups = {}
    tables = log_dir / "wandb/latest-run/files/media/table/training/filter_groups"
    for table in tables.glob("filtered_reward_counts_*.table.json"):
        for step, values in json.loads(table.read_text())["data"]:
            counts = Counter()
            for pair in values.split(","):
                reward, number = pair.split(":")
                if float(reward) not in (0, 1) or int(number) < 0:
                    raise ValueError(f"Invalid reward counts at step {step}")
                counts[int(float(reward))] += int(number)
            if groups.setdefault(step, counts) != counts:
                raise ValueError(f"Conflicting filtered counts at step {step}")
    return groups


def recover(log_dir, step, metrics, filtered, n):
    if metrics.get("training/off_policy/evicted_samples") or metrics.get(
        "training/filter_groups/discarded_surplus_samples"
    ):
        raise ValueError(f"Unobserved discarded groups at step {step}")
    if sum(filtered.values()) != metrics.get("training/filter_groups/evicted_samples", 0):
        raise ValueError(f"Missing filtered counts at step {step}")
    prompts = defaultdict(list)
    with (log_dir / f"rollout_data/{step}.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["step"] != step or row["score"] not in (0, 1) or row["acc"] != row["score"]:
                raise ValueError(f"Expected aligned binary accuracy at step {step}")
            prompts[row["uid"].rsplit("_", 2)[0]].append(row["score"])
    counts = Counter()
    for scores in prompts.values():
        if len(scores) != n:
            raise ValueError(f"Incomplete prompt at step {step}")
        counts.update(group_counts(scores))
    if (
        counts["groups"] != metrics["rollout/prompt_count"]
        or counts["correct"] != metrics["rollout/prompt_all_correct_count"]
        or counts["incorrect"] != metrics["rollout/prompt_all_incorrect_count"]
        or counts["score"] / counts["rows"] != metrics["critic/score/mean"]
    ):
        raise ValueError(f"Training log and rollout disagree at step {step}")
    for score, number in filtered.items():
        for _ in range(number):
            counts.update(group_counts([score] * n))
    counts["failed"] = int(metrics.get("training/rollout_failure/evicted_samples", 0))
    return {"training/global_step": step, **raw_rollout_metrics(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_dir", type=Path)
    args = parser.parse_args()
    filtered = filtered_groups(args.log_dir)
    steps = {}
    with (args.log_dir / "log_rank0.log").open(errors="replace") as stream:
        header = stream.read(1500000)
        if "algorithm.filter_groups.metric=reward" not in header:
            raise ValueError("Need canonical reward filtering")
        n = int(re.search(r"actor_rollout_ref.rollout.n=(\d+)", header)[1])
        stream.seek(0)
        for line in stream:
            if "critic/score/mean:" not in line:
                continue
            metrics = {k: float(v) for k, v in re.findall(r"(\S+):([-+0-9.eE]+)(?=\s|$)", line)}
            step = int(metrics["step"])
            if step in steps:
                raise ValueError(f"Duplicate step {step}")
            steps[step] = metrics
    if not steps or sorted(steps) != list(range(1, len(steps) + 1)):
        raise ValueError("Expected contiguous steps starting at 1")
    rows = [recover(args.log_dir, s, steps[s], filtered.get(s, Counter()), n) for s in sorted(steps)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
