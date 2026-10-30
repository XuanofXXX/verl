# Copyright 2026 Bytedance Ltd. and/or its affiliates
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
"""Attach top-level ByteDance checkers to original CodeContests problems/tests."""

import argparse
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from examples.codecontests.prepare_data import TEST_GROUPS
from examples.codecontests.prepare_data import convert_problem as convert_original
from examples.codecontests.prepare_data import local_shards as original_shards

PLATFORMS = {1: "CodeChef", 2: "Codeforces", 5: "AtCoder", 6: "AIZU"}


def load_checkers(directory):
    import pyarrow.parquet as pq

    # Deliberately non-recursive: only the top-level checker dataset is used.
    files = sorted(Path(directory).glob("part-*-of-*.parquet"))
    if not files:
        raise ValueError(f"No top-level checker shards in {directory}")
    matches = [re.fullmatch(r"part-(\d+)-of-(\d+)\.parquet", p.name) for p in files]
    if any(m is None for m in matches) or len({int(m[2]) for m in matches}) != 1:
        raise ValueError("Unrecognized or mixed checker shard names")
    expected = int(matches[0][2])
    if sorted(int(m[1]) for m in matches) != list(range(expected)):
        raise ValueError("Incomplete top-level checker download")
    checkers = {}
    for path in files:
        with pq.ParquetFile(path) as source:
            for batch in source.iter_batches(columns=["source", "id", "checker"], use_threads=False):
                for row in batch.to_pylist():
                    key = (row["source"], row["id"])
                    if key in checkers:
                        raise ValueError(f"Duplicate checker identity: {key}")
                    checker = row["checker"]
                    if isinstance(checker, str) and checker.strip():
                        checkers[key] = checker
    return checkers


def problem_key(problem):
    source = problem["source"]
    platform = PLATFORMS.get(source)
    if source == 2:
        problem_id = f"{problem['cf_contest_id']}_{problem['cf_index']}"
    else:
        problem_id = problem["name"].split()[0]
    return platform, problem_id


def convert_problem(problem, split, index, checkers, *, multi_turn=False):
    checker = checkers.get(problem_key(problem))
    if checker is None:
        return None
    record = convert_original(problem, split, index, multi_turn=multi_turn)
    if record is None:
        return None
    truth = json.loads(record["reward_model"]["ground_truth"])
    truth["checker"] = checker
    record["reward_model"]["ground_truth"] = json.dumps(truth, ensure_ascii=False)
    # This marker prevents an accidental loss of checker metadata becoming a
    # silent token-comparison fallback. It does not denote a change of dataset.
    record["extra_info"]["requires_checker"] = True
    if multi_turn:
        arguments = record["extra_info"]["tools_kwargs"]["run_codecontests_tests"]["create_kwargs"]
        public = json.loads(arguments["public_tests"])
        public["checker"] = checker
        arguments["public_tests"] = json.dumps(public, ensure_ascii=False)
    return record


def prepare(input_dir, checker_dir, output_dir, *, splits=("train", "valid", "test"), multi_turn=False, limit=0):
    import pyarrow as pa
    import pyarrow.parquet as pq

    checkers = load_checkers(checker_dir)
    shards = {split: original_shards(input_dir, split) for split in splits}
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory; refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="cc-checkers-") as work:
        temporary = Path(work)
        for split, files in shards.items():
            stats = Counter(read=0, written=0, missing_checker=0, unusable=0)
            writer = None
            try:
                for path in files:
                    with pq.ParquetFile(path) as source:
                        columns = [
                            "name",
                            "description",
                            "time_limit",
                            "input_file",
                            "output_file",
                            "source",
                            "cf_contest_id",
                            "cf_index",
                            *TEST_GROUPS,
                        ]
                        for batch in source.iter_batches(batch_size=1, columns=columns, use_threads=False):
                            problem = batch.to_pylist()[0]
                            index = stats["read"]
                            stats["read"] += 1
                            if problem_key(problem) not in checkers:
                                stats["missing_checker"] += 1
                                continue
                            record = convert_problem(problem, split, index, checkers, multi_turn=multi_turn)
                            if record is None:
                                stats["unusable"] += 1
                                continue
                            table = pa.Table.from_pylist([record])
                            if writer is None:
                                writer = pq.ParquetWriter(temporary / f"{split}.parquet", table.schema)
                            writer.write_table(table)
                            stats["written"] += 1
                            if limit and stats["written"] >= limit:
                                break
                    if limit and stats["written"] >= limit:
                        break
                if writer is None:
                    raise ValueError(f"No usable problems with a checker in {split}")
            finally:
                if writer is not None:
                    writer.close()
            counts[split] = dict(stats)
            print(f"{split}: {dict(stats)}", flush=True)
        manifest = {
            "counts": counts,
            "checker_count": len(checkers),
            "multi_turn": multi_turn,
            "limit_per_split": limit,
            "input_dir": str(Path(input_dir).resolve()),
            "checker_dir": str(Path(checker_dir).resolve()),
            "missing_checker_policy": "exclude",
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2))
        temporary.rename(destination)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=str(Path(__file__).parent.parent / "codecontests/raw_data"))
    parser.add_argument("--checker-dir", default=str(Path(__file__).parent / "raw_codecontestsplus"))
    parser.add_argument("--output-dir")
    parser.add_argument("--splits", nargs="+", choices=["train", "valid", "test"], default=["train", "valid", "test"])
    parser.add_argument("--multi-turn", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Maximum retained problems per split; 0 means all")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    if args.output_dir is None:
        args.output_dir = "data/codecontests_checkers_multiturn" if args.multi_turn else "data/codecontests_checkers"
    prepare(**vars(args))


if __name__ == "__main__":
    main()
