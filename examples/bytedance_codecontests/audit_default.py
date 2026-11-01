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
"""Audit native default generators, validators and checkers; never alter input data.

All commands of a passing problem are checked. Stop at the first failed command
per problem. One runnable upstream C++ correct submission supplies references;
this is compatibility testing, not a TPR/TNR measurement or semantic proof.
"""

import argparse
import hashlib
import json
import math
import os
import shlex
import signal
import subprocess
import tempfile
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.bytedance_codecontests.checker import DEFAULT_TESTLIB, compile_checker
from examples.bytedance_codecontests.filter_tests import run_judge, sha256


def commands(text):
    result = []
    for number, line in enumerate(text.splitlines(), 1):
        args = shlex.split(line, comments=True)
        if not args:
            continue
        if args[0] not in ("./gen", "gen", "./generator", "generator"):
            raise ValueError(f"Unsupported command on line {number}: {line}")
        if any("$" in token or "`" in token for token in args):
            raise ValueError(f"Unsupported shell expansion on line {number}: {line}")
        if any(token in {";", "|", "||", "&&", ">", ">>", "<", "&"} for token in args):
            raise ValueError(f"Shell operators on line {number}: {line}")
        result.append((number, line, args[1:]))
    if not result:
        raise ValueError("No generator commands")
    return result


def execute(binary, args, directory, *, output, stdin=None, timeout=5, memory_mb=256, output_mb=64):
    """Execute argv directly, bounded output, address space, CPU and wall time."""
    cpu = max(1, math.ceil(timeout))
    command = [
        "prlimit",
        f"--as={memory_mb * 1024**2}",
        f"--cpu={cpu}:{cpu + 1}",
        f"--fsize={output_mb * 1024**2}",
        "--core=0",
        "--",
        str(binary),
        *args,
    ]
    with (directory / output).open("wb") as dest, tempfile.TemporaryFile() as log:
        source = (directory / stdin).open("rb") if stdin else None
        try:
            process = subprocess.Popen(
                command,
                cwd=directory,
                stdin=source or subprocess.DEVNULL,
                stdout=dest,
                stderr=log,
                start_new_session=True,
            )
            timed_out = False
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            log.seek(0)
            message = log.read(4096).decode(errors="replace")
            if timed_out:
                return "timeout", message
            return process.returncode, message
        finally:
            if source:
                source.close()


def audit(row):
    report = {
        "source": row["source"],
        "id": row["id"],
        "title": row["title"],
        "status": "failed",
        "stage": "structure",
        "cases_passed": 0,
    }
    started = time.monotonic()
    try:
        for key in ("validator", "checker", "generator", "generator_cmd"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"Empty {key}")
        specs = commands(row["generator_cmd"])
        report["commands_total"] = len(specs)
        binaries = {}
        for key in ("checker", "validator", "generator"):
            report["stage"] = key + "_compile"
            binaries[key] = compile_checker(row[key])
        report["stage"] = "reference_compile"
        errors = []
        reference = None
        for index, submission in row["references"]:
            try:
                reference = compile_checker(submission["code"])
                report["reference_index"] = index
                report["reference_sha256"] = hashlib.sha256(submission["code"].encode()).hexdigest()
                break
            except (ValueError, RuntimeError, TimeoutError) as error:
                errors.append(str(error)[:4096])
        report["reference_compile_failures"] = errors
        if reference is None:
            raise ValueError("No compilable C++ reference among first three C++ correct submissions")
        with tempfile.TemporaryDirectory(prefix="cc-default-audit-") as work:
            directory = Path(work)
            for number, line, args in specs:
                report.update(command_line=number, command=line, stage="generator")
                code, message = execute(binaries["generator"], args, directory, output="stdin")
                if code != 0:
                    report.update(returncode=code, reason=message)
                    break
                report["input_sha256"] = sha256(directory / "stdin")
                report["stage"] = "validator"
                code, message = run_judge(binaries["validator"], directory, validator=True)
                if code != 0:
                    report.update(returncode=code, reason=message)
                    break
                report["stage"] = "reference_execution"
                # Give known correct submissions their declared memory and 2x time
                # (minimum 5 s, maximum 30 s), distinct from the judge's limits.
                timeout = min(30, max(5, 2 * (row["time_limit"] or 2000) / 1000))
                memory = max(256, row["memory_limit"] or 256)
                code, message = execute(
                    reference, [], directory, output="answer", stdin="stdin", timeout=timeout, memory_mb=memory
                )
                if code != 0:
                    report.update(returncode=code, reason=message)
                    break
                (directory / "stdout").write_bytes((directory / "answer").read_bytes())
                report["stage"] = "checker_selfcheck"
                code, message = run_judge(binaries["checker"], directory)
                if code != 0:
                    report.update(returncode=code, reason=message)
                    break
                report["cases_passed"] += 1
            else:
                report.update(status="passed", stage="complete")
            if report["status"] != "passed" and (directory / "stdin").exists():
                with (directory / "stdin").open("rb") as stream:
                    report["input_prefix"] = stream.read(4096).decode(errors="replace")
    except (ValueError, RuntimeError, TimeoutError) as error:
        report["reason"] = f"{type(error).__name__}: {error}"[:8192]
    if report["status"] == "failed" and report["stage"] in ("structure", "reference_compile"):
        report["status"] = "unverified"
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return report


def records(root):
    import pyarrow.parquet as pq

    columns = [
        "source",
        "id",
        "title",
        "time_limit",
        "memory_limit",
        "validator",
        "checker",
        "generator",
        "generator_cmd",
        "correct_submissions",
    ]
    for path in sorted(root.glob("part-*.parquet")):
        with pq.ParquetFile(path) as source:
            for batch in source.iter_batches(batch_size=8, columns=columns, use_threads=False):
                for row in batch.to_pylist():
                    row["references"] = []
                    for index, submission in enumerate(row.pop("correct_submissions") or []):
                        if submission["language"] == "cpp":
                            row["references"].append((index, submission))
                            if len(row["references"]) == 3:
                                break
                    yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("examples/bytedance_codecontests/raw_codecontestsplus"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = {
        "input_dir": str(args.input_dir.resolve()),
        "workers": args.workers,
        "limit": args.limit,
        "policy": "all_generator_commands_stop_at_first_failure_per_problem_one_cpp_reference",
        "generator_limits": {"seconds": 5, "memory_mib": 256, "output_mib": 64},
        "judge_limits": {"seconds": 5, "memory_mib": 256, "output_mib": 1},
        "reference_limits": {
            "seconds": "2x declared, minimum 5, maximum 30",
            "memory_mib": "max(256, declared)",
            "output_mib": 64,
        },
        "audit_sha256": sha256(__file__),
        "testlib_sha256": sha256(DEFAULT_TESTLIB),
        "checker_runtime_sha256": sha256(Path(__file__).with_name("checker.py")),
        "input_sha256": {str(p): sha256(p) for p in sorted(args.input_dir.glob("part-*.parquet"))},
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    stats = Counter()
    with (args.output_dir / "audit.jsonl").open("w") as log, ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = deque()

        def consume():
            report = pending.popleft().result()
            log.write(json.dumps(report, ensure_ascii=False) + "\n")
            log.flush()
            stats["problems"] += 1
            stats[report["status"]] += 1
            stats["cases_passed"] += report["cases_passed"]
            if report["status"] != "passed":
                stats["failure_" + report["stage"]] += 1
            if stats["problems"] % 25 == 0:
                print(json.dumps(dict(stats, elapsed_seconds=round(time.monotonic() - started))), flush=True)

        for index, row in enumerate(records(args.input_dir)):
            if args.limit and index >= args.limit:
                break
            pending.append(pool.submit(audit, row))
            if len(pending) >= args.workers * 2:
                consume()
        while pending:
            consume()
    manifest.update(counts=dict(stats), elapsed_seconds=time.monotonic() - started, completed=True)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["counts"]), flush=True)


if __name__ == "__main__":
    main()
