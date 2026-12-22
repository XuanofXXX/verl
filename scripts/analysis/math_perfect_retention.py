"""Summarize complete V1 DAPO perfect-set validation dumps, one group per source row."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq


def prompts(path):
    for row in pq.read_table(path, columns=["prompt", "reward_model"]).to_pylist():
        yield row["prompt"][0]["content"].strip(), str(row["reward_model"]["ground_truth"])


def summarize(path, expected, train):
    groups = defaultdict(dict)
    keys = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            uid, sample, turn = row["uid"].rsplit("_", 2)
            key = row["input"].removeprefix("user\n").removesuffix("\nassistant\n<think>\n").strip(), str(row["gts"])
            if turn != "0" or keys.setdefault(uid, key) != key or int(sample) in groups[uid]:
                raise ValueError(f"Unexpected group or duplicate sample: {row['uid']}")
            groups[uid][int(sample)] = int(row["acc"])
    if Counter(keys.values()) != expected or any(v.keys() != set(range(16)) for v in groups.values()):
        raise ValueError(f"Incomplete or mismatched evaluation: {path} ({len(groups)} groups)")
    for label, exclude in [("all", set()), ("excluding training prompts", train)]:
        counts = [sum(v.values()) for uid, v in groups.items() if keys[uid][0] not in exclude]
        n = len(counts)
        print(
            path,
            label,
            n,
            f"16/16={counts.count(16)} ({counts.count(16) / n:.2%})",
            f"0/16={counts.count(0)} ({counts.count(0) / n:.2%})",
            f"accuracy={sum(counts) / (16 * n):.2%}",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    expected = Counter(prompts("data/dapo_math_perfect_20261205/eval.parquet"))
    train = {q for q, _ in prompts("data/dapo_math_ranked_20261205/train.parquet")}
    for path in args.files:
        summarize(path, expected, train)
