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
"""Audit prepared checkers against their reference answers without running a model.

This is a compatibility check, not a proof of checker correctness. Inputs and
answers remain untouched. A rejected reference is never converted to a reward.
"""

import argparse
import json
import tempfile
from pathlib import Path

from examples.bytedance_codecontests.checker import compile_checker, judge_output


def audit_record(record, *, compile_only=False):
    info = record["extra_info"]
    result = {"name": info["name"], "split": info["split"], "index": info["index"], "checked_cases": 0}
    try:
        cases = json.loads(record["reward_model"]["ground_truth"])
        binary = compile_checker(cases["checker"])
        if not compile_only:
            if not cases["inputs"] or len(cases["inputs"]) != len(cases["outputs"]):
                raise ValueError("Expected nonempty aligned tests")
            with tempfile.TemporaryDirectory(prefix="cc-checker-audit-") as work:
                directory = Path(work)
                for index, (stdin, answer) in enumerate(zip(cases["inputs"], cases["outputs"], strict=True)):
                    result["case_index"] = index
                    (directory / "stdin").write_text(stdin, encoding="utf-8")
                    (directory / "answer").write_text(answer, encoding="utf-8")
                    (directory / "stdout").write_text(answer, encoding="utf-8")
                    passed, status, message = judge_output(binary, directory)
                    if not passed:
                        raise RuntimeError(f"Checker rejected its reference ({status}): {message}")
                    result["checked_cases"] += 1
        result.pop("case_index", None)
        result["status"] = "compiled" if compile_only else "reference_checks_passed"
    except (RuntimeError, TimeoutError, ValueError, OSError) as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    return result


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", nargs="+")
    parser.add_argument("--report", required=True, help="New JSONL report; existing files are never overwritten")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--name", action="append", help="Audit only these exact problem names (repeatable)")
    parser.add_argument("--limit", type=int, default=0, help="Maximum problems to audit; 0 means all")
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("limit must be nonnegative")
    checked = failed = 0
    with Path(args.report).open("x", encoding="utf-8") as report:
        for path in args.parquet:
            with pq.ParquetFile(path) as source:
                for batch in source.iter_batches(
                    batch_size=1, columns=["extra_info", "reward_model"], use_threads=False
                ):
                    record = batch.to_pylist()[0]
                    if args.name and record["extra_info"]["name"] not in args.name:
                        continue
                    result = audit_record(record, compile_only=args.compile_only)
                    report.write(json.dumps(result, ensure_ascii=False) + "\n")
                    report.flush()
                    checked += 1
                    failed += result["status"] == "failed"
                    print(f"{checked}: {result['name']}: {result['status']}", flush=True)
                    if args.limit and checked >= args.limit:
                        break
            if args.limit and checked >= args.limit:
                break
    print(f"Audited {checked} problems; {failed} failed; report: {args.report}")
    return int(failed > 0 or checked == 0)


if __name__ == "__main__":
    raise SystemExit(main())
