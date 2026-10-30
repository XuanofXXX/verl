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
"""Evaluate a Python solution against one problem in a prepared verl Parquet."""

import argparse
import json
from pathlib import Path

from examples.codecontests.local_scoring import evaluate, extract_code


def load_problem(path, row):
    import pyarrow.parquet as pq

    if row < 0:
        raise ValueError("--row must be nonnegative")
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=16, use_threads=False):
            if row < batch.num_rows:
                return batch.slice(row, 1).to_pylist()[0]
            row -= batch.num_rows
    raise ValueError("Requested row is outside the dataset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Prepared CodeContests Parquet")
    parser.add_argument("--row", type=int, default=0, help="Zero-based problem row")
    parser.add_argument("--code", required=True, help="Python source, or model response with a Python code block")
    parser.add_argument("--timeout", type=float, default=5, help="Wall-clock seconds per test")
    parser.add_argument("--memory-mb", type=int, default=1024)
    parser.add_argument("--output", help="Optional result JSON path")
    args = parser.parse_args()
    problem = load_problem(args.data, args.row)
    text = Path(args.code).read_text(encoding="utf-8")
    code = extract_code(text) or text
    result = evaluate(
        code,
        problem["reward_model"]["ground_truth"],
        timeout=args.timeout,
        memory_limit_mb=args.memory_mb,
    )
    result.update({"problem": problem["extra_info"]["name"], "row": args.row, "backend": "local"})
    serialized = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
