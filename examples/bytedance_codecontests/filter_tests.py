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
"""Filter original tests using input validators and reference-answer checker self-tests.

Writes a new dataset atomically, preserving splits and the public/hidden boundary.
This checks compatibility, not the checker's ability to reject every wrong solution.
"""

import argparse
import copy
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from examples.bytedance_codecontests.checker import DEFAULT_TESTLIB, compile_checker
from examples.bytedance_codecontests.prepare_data import problem_key
from examples.codecontests.prepare_data import TEST_GROUPS, local_shards


def run_judge(binary, directory, *, validator=False):
    """Same 5s/256MiB/1MiB limits as the training judge, without Python startup per case."""
    command = ["prlimit", "--as=268435456", "--cpu=5:6", "--fsize=1048576", "--core=0", "--", str(binary)]
    if not validator:
        command += ["stdin", "stdout", "answer"]
    with (directory / "stdin").open("rb") as source, tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            command,
            cwd=directory,
            stdin=source if validator else subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            raise TimeoutError("Judge exceeded 5 second wall limit") from None
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        log.seek(0)
        return process.returncode, log.read(4096).decode("utf-8", errors="replace")


def filter_record(record, validator_source, test_counts=None):
    row = copy.deepcopy(record)
    info = row["extra_info"]
    cases = json.loads(row["reward_model"]["ground_truth"])
    counts = info.get("test_counts") or test_counts
    if counts is None:
        raise ValueError(f"Missing original test counts: {info['name']}")
    total = len(cases["inputs"])
    if total != len(cases["outputs"]) or total != sum(counts[g] for g in TEST_GROUPS):
        raise ValueError(f"Unaligned tests: {info['name']}")
    public_args = info.get("tools_kwargs", {}).get("run_codecontests_tests", {}).get("create_kwargs")
    if public_args is not None:
        public = json.loads(public_args["public_tests"])
        n_public = counts["public_tests"]
        if (public["inputs"], public["outputs"], public["checker"]) != (
            cases["inputs"][:n_public],
            cases["outputs"][:n_public],
            cases["checker"],
        ):
            raise ValueError(f"Public tests differ from scoring tests: {info['name']}")
    report = dict(name=info["name"], split=info["split"], index=info["index"], before=total, removed=[])
    try:
        checker = compile_checker(cases["checker"])
        validator = compile_checker(validator_source)
    except (RuntimeError, TimeoutError) as error:
        report.update(after=0, status="dropped", reason=f"compile: {error}")
        return None, report
    keep = []
    new_counts = {g: 0 for g in TEST_GROUPS}
    groups = [g for g in TEST_GROUPS for _ in range(counts[g])]
    # Identical input/output pairs need only one check within this problem.
    verdicts = {}
    with tempfile.TemporaryDirectory(prefix="cc-filter-") as work:
        directory = Path(work)
        for index, (stdin, answer) in enumerate(zip(cases["inputs"], cases["outputs"], strict=True)):
            key = (stdin, answer)
            if key not in verdicts:
                (directory / "stdin").write_text(stdin, encoding="utf-8")
                (directory / "answer").write_text(answer, encoding="utf-8")
                (directory / "stdout").write_text(answer, encoding="utf-8")
                reason = None
                try:
                    status, message = run_judge(validator, directory, validator=True)
                    if status:
                        reason = f"validator ({status}): {message}"
                    else:
                        status, message = run_judge(checker, directory)
                        if status:
                            reason = f"reference ({status}): {message}"
                except (RuntimeError, TimeoutError) as error:
                    reason = f"reference/validator: {error}"
                verdicts[key] = reason
            reason = verdicts[key]
            if reason is None:
                keep.append(index)
                new_counts[groups[index]] += 1
            else:
                report["removed"].append(dict(case_index=index, group=groups[index], reason=reason))
    report.update(after=len(keep), status="kept" if keep else "dropped")
    if not keep:
        return None, report
    cases["inputs"] = [cases["inputs"][i] for i in keep]
    cases["outputs"] = [cases["outputs"][i] for i in keep]
    row["reward_model"]["ground_truth"] = json.dumps(cases, ensure_ascii=False)
    if public_args is not None:
        n_public = new_counts["public_tests"]
        public["inputs"], public["outputs"] = cases["inputs"][:n_public], cases["outputs"][:n_public]
        public_args["public_tests"] = json.dumps(public, ensure_ascii=False)
    info["num_tests"] = len(keep)
    if "test_counts" in info:
        info["test_counts"] = new_counts
    return row, report


def load_validators(root):
    import pyarrow.parquet as pq

    result = {}
    for path in sorted(Path(root).glob("part-*.parquet")):
        with pq.ParquetFile(path) as source:
            for batch in source.iter_batches(columns=["source", "id", "checker", "validator"], use_threads=False):
                for row in batch.to_pylist():
                    key = row["source"], row["id"]
                    if key in result:
                        raise ValueError(f"Duplicate identity: {key}")
                    result[key] = row["checker"], row["validator"]
    if not result:
        raise ValueError("No validators found")
    return result


def original_identities(root, split):
    import pyarrow.parquet as pq

    result = []
    for path in local_shards(root, split):
        with pq.ParquetFile(path) as source:
            for batch in source.iter_batches(
                columns=["source", "cf_contest_id", "cf_index", "name", *TEST_GROUPS], use_threads=False
            ):
                result.extend(
                    (row["name"], problem_key(row), {g: len(row[g]["input"]) for g in TEST_GROUPS})
                    for row in batch.to_pylist()
                )
    return result


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_filtered(input_dir, output_dir, *, workers=32):
    import pyarrow as pa
    import pyarrow.parquet as pq

    input_dir, output_dir = Path(input_dir).resolve(), Path(output_dir).resolve()
    if shutil.which("prlimit") is None:
        raise RuntimeError("Install util-linux prlimit before filtering")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite {output_dir}")
    origin = json.loads((input_dir / "manifest.json").read_text())
    validators = load_validators(origin["checker_dir"])
    print(f"Loaded {len(validators)} validator/checker pairs", flush=True)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # A named staging directory retains diagnostics on interruption, but is never used for training.
    staging = output_dir.with_name(output_dir.name + ".incomplete")
    try:
        staging.mkdir()
    except FileExistsError:
        # Keep diagnostics from previous failures and allow the same command to be retried.
        staging = Path(tempfile.mkdtemp(prefix=staging.name + "-", dir=output_dir.parent))
    print(f"Staging output in {staging}", flush=True)
    manifest = dict(
        input_dir=str(input_dir),
        policy="validator_accepts_input_and_checker_accepts_reference",
        public_tests="filtered_with_same_mask_as_scoring_tests",
        workers=workers,
        multi_turn=origin.get("multi_turn", False),
        counts={},
        testlib_sha256=sha256(os.environ.get("CODECONTESTS_TESTLIB", DEFAULT_TESTLIB)),
        filter_sha256=sha256(__file__),
        checker_runtime_sha256=sha256(Path(__file__).with_name("checker.py")),
        source_sha256={},
        output_sha256={},
    )
    started = time.monotonic()
    for split in ("valid", "test", "train"):
        identities = original_identities(origin["input_dir"], split)
        path = input_dir / f"{split}.parquet"
        manifest["source_sha256"][split] = sha256(path)
        stats = Counter(problems_before=0, problems_after=0, tests_before=0, tests_after=0)
        with (
            pq.ParquetFile(path) as source,
            pq.ParquetWriter(staging / f"{split}.parquet", source.schema_arrow) as writer,
            (staging / f"{split}.audit.jsonl").open("w", encoding="utf-8") as report_file,
            ThreadPoolExecutor(max_workers=workers) as pool,
        ):
            pending = deque()

            def consume(pending=pending, stats=stats, split=split):
                row, report = pending.popleft().result()
                report_file.write(json.dumps(report, ensure_ascii=False) + "\n")
                report_file.flush()
                stats["problems_before"] += 1
                stats["tests_before"] += report["before"]
                stats["tests_after"] += report["after"]
                if row is not None:
                    writer.write_table(pa.Table.from_pylist([row], schema=source.schema_arrow))
                    stats["problems_after"] += 1
                if stats["problems_before"] % 25 == 0:
                    print(f"{split}: {dict(stats)} elapsed={time.monotonic() - started:.0f}s", flush=True)

            for batch in source.iter_batches(batch_size=1, use_threads=False):
                row = batch.to_pylist()[0]
                info = row["extra_info"]
                name, key, counts = identities[info["index"]]
                if name != info["name"] or info["split"] != split:
                    raise ValueError(f"Identity mismatch: {info['name']}")
                checker, validator = validators[key]
                if checker != json.loads(row["reward_model"]["ground_truth"])["checker"]:
                    raise ValueError(f"Checker mismatch: {name}")
                if not isinstance(validator, str) or not validator.strip():
                    raise ValueError(f"Missing validator: {name}")
                pending.append(pool.submit(filter_record, row, validator, counts))
                if len(pending) >= workers * 2:
                    consume()
            while pending:
                consume()
        if stats["problems_after"] == 0:
            raise ValueError(f"No retained problems in {split}; refusing to publish")
        manifest["counts"][split] = dict(stats)
        manifest["output_sha256"][split] = sha256(staging / f"{split}.parquet")
        print(f"Completed {split}: {dict(stats)}", flush=True)
    manifest["elapsed_seconds"] = time.monotonic() - started
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    staging.rename(output_dir)
    print(f"Published {output_dir}", flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/codecontests_checkers")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("workers must be positive")
    prepare_filtered(**vars(args))


if __name__ == "__main__":
    main()
