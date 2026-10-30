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
"""Convert CodeContests stdin/stdout problems to verl records."""

import argparse
import json
import re
from pathlib import Path

from examples.codecontests.time_limits import attach_time_limit, raw_time_limit_seconds

TEST_GROUPS = ("public_tests", "private_tests", "generated_tests")
MULTITURN_INSTRUCTION = (
    "Solve the programming problem with a complete Python 3 program reading stdin and writing stdout. "
    "You may call run_codecontests_tests with your complete Python source to test and debug it. "
    "The tool checks only public examples; passing them does not guarantee correctness on hidden tests. "
    "Use the execution feedback to revise your solution when useful. "
    "You have at most 2 tool calls. After that, submit your best solution without calling a tool. "
    "Your final response must contain the complete solution in a ```python code block."
)


def convert_problem(problem, split, index, *, multi_turn=False):
    if problem.get("input_file") or problem.get("output_file"):
        return None  # File-based tasks need a different execution harness.
    inputs, outputs = [], []
    for key in TEST_GROUPS:
        tests = problem[key]
        if len(tests["input"]) != len(tests["output"]):
            raise ValueError(f"Mismatched test pairs: {problem['name']} / {key}")
        inputs.extend(tests["input"])
        outputs.extend(tests["output"])
    if not inputs:
        return None
    record = {
        "data_source": "codecontests",
        "prompt": [
            {
                "role": "user",
                "content": problem["description"]
                + (
                    "\n\nWrite a Python 3 program that reads stdin and writes stdout. "
                    "Return your complete solution in a ```python code block."
                ),
            }
        ],
        "ability": "code",
        "reward_model": {"style": "rule", "ground_truth": json.dumps({"inputs": inputs, "outputs": outputs})},
        "extra_info": {"index": index, "split": split, "name": problem["name"], "num_tests": len(inputs)},
    }
    if multi_turn:
        # The final judge stays identical; only public tests are exposed to the tool.
        public = problem["public_tests"]
        record["agent_name"] = "codecontests_tool_agent"
        record["prompt"] = [
            {"role": "system", "content": MULTITURN_INSTRUCTION},
            {"role": "user", "content": problem["description"]},
        ]
        record["extra_info"].update(
            {
                "test_counts": {group: len(problem[group]["input"]) for group in TEST_GROUPS},
                "feedback_test_groups": ["public_tests"],
                "scoring_test_groups": list(TEST_GROUPS),
                "need_tools_kwargs": True,
                "tools_kwargs": {
                    "run_codecontests_tests": {
                        "create_kwargs": {
                            "public_tests": json.dumps({"inputs": public["input"], "outputs": public["output"]})
                        }
                    }
                },
            }
        )
    return attach_time_limit(record, raw_time_limit_seconds(problem.get("time_limit")))


def local_shards(input_dir, split):
    """Find and validate a complete split without contacting any remote service."""
    import pyarrow.parquet as pq

    root = Path(input_dir).expanduser().resolve()
    directory = root / "data" if (root / "data").is_dir() else root
    files = sorted(directory.glob(f"{split}-*.parquet"))
    if not files:
        raise ValueError(f"No {split} shards in {directory}; wait for the download or check --input-dir")
    pattern = re.compile(rf"{re.escape(split)}-(\d+)-of-(\d+)(?:-[^.]+)?\.parquet")
    indices, totals = [], set()
    for path in files:
        match = pattern.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unrecognized shard filename: {path}")
        indices.append(int(match[1]))
        totals.add(int(match[2]))
    if len(totals) != 1:
        raise ValueError(f"Mixed shard counts for {split} in {directory}")
    expected = totals.pop()
    if expected < 1 or sorted(indices) != list(range(expected)):
        missing = sorted(set(range(expected)) - set(indices))
        raise ValueError(
            f"Incomplete or duplicate {split} shards: found {len(files)}, expected {expected}; "
            f"missing indices: {missing}. Wait for the download to finish."
        )
    for path in files:
        try:
            with pq.ParquetFile(path):
                pass
        except Exception as error:
            raise ValueError(f"Unreadable Parquet shard {path}; download may still be in progress") from error
    print(f"Found {len(files)} local {split} shards in {directory}", flush=True)
    return files


def convert_shards(files, output_path, split, limit=0, *, multi_turn=False):
    """Read only local files, with bounded memory and atomic output replacement."""
    import tempfile

    import pyarrow as pa
    import pyarrow.parquet as pq

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count, index = 0, 0
    writer = None
    with tempfile.NamedTemporaryFile(dir=output_path.parent, suffix=".parquet", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        for filename in files:
            # No remote filesystem and no Arrow background scan threads.
            with pq.ParquetFile(filename) as source:
                columns = ["name", "description", "input_file", "output_file", "time_limit", *TEST_GROUPS]
                for batch in source.iter_batches(batch_size=16, columns=columns, use_threads=False):
                    records = []
                    for problem in batch.to_pylist():
                        record = convert_problem(problem, split, index, multi_turn=multi_turn)
                        index += 1
                        if record is not None:
                            records.append(record)
                            count += 1
                        if limit and count >= limit:
                            break
                    if records:
                        table = pa.Table.from_pylist(records)
                        if writer is None:
                            writer = pq.ParquetWriter(temporary, table.schema)
                        writer.write_table(table)
                    if limit and count >= limit:
                        break
            if limit and count >= limit:
                break
        if writer is None:
            raise ValueError(f"No usable problems in {split}")
        writer.close()
        writer = None
        temporary.replace(output_path)
        print(f"Wrote {count} problems to {output_path}", flush=True)
        return count
    finally:
        if writer is not None:
            writer.close()
        temporary.unlink(missing_ok=True)


def prepare(output_dir, splits, limit, input_dir, *, multi_turn=False):
    # Validate every requested split before replacing any previous output.
    shards = {split: local_shards(input_dir, split) for split in splits}
    for split in splits:
        convert_shards(shards[split], Path(output_dir) / f"{split}.parquet", split, limit, multi_turn=multi_turn)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--multi-turn", action="store_true", help="Prepare ToolAgentLoop prompts and public-test arguments"
    )
    parser.add_argument(
        "--output-dir", help="Default: data/codecontests (single turn), data/codecontests_multiturn (--multi-turn)"
    )
    parser.add_argument("--splits", nargs="+", choices=["train", "valid", "test"], default=["train", "valid", "test"])
    parser.add_argument(
        "--input-dir",
        default=str(Path(__file__).parent / "raw_data"),
        help="Local downloaded dataset root (containing data/) or the shard directory; no network access",
    )
    parser.add_argument("--limit", type=int, default=0, help="0 means all eligible problems")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    output_dir = args.output_dir or ("data/codecontests_multiturn" if args.multi_turn else "data/codecontests")
    prepare(output_dir, args.splits, args.limit, args.input_dir, multi_turn=args.multi_turn)
