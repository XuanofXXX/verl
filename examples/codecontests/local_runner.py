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
"""Linux subprocess evaluator. Resource limits are not a security sandbox."""

import math
import os
import signal
import subprocess
import tempfile
import time
from concurrent.futures import CancelledError
from pathlib import Path

from examples.codecontests.judge_python import CHILD_ENV, isolated_environment, judge_python

_CHILD = Path(__file__).resolve().with_name("_solution_child.py")


def check_correctness(
    code,
    cases,
    timeout=10,
    memory_limit_mb=1024,
    output_limit_mb=8,
    stop_on_failure=False,
    failure_details=None,
    progress_callback=None,
):
    results, statuses = [], []
    for result in iter_test_results(
        code,
        cases,
        timeout=timeout,
        memory_limit_mb=memory_limit_mb,
        output_limit_mb=output_limit_mb,
        diagnostic_chars=1024 if failure_details is not None else 0,
        progress_callback=progress_callback,
    ):
        if failure_details is not None and not result["passed"] and not failure_details:
            failure_details.append(result)
        results.append(result["passed"])
        # Preserve the original scoring API; the tool exposes the more specific status.
        status = result["status"]
        statuses.append("runtime_error" if status == "output_limit" else status)
        if stop_on_failure and not result["passed"]:
            break
    return results, statuses


def truncate_text(text, limit, *, tail=False):
    """Keep the exception type/message at the end of a long traceback."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    marker = "\n...[truncated]...\n"
    if limit <= len(marker):
        return marker[:limit]
    return marker + text[-(limit - len(marker)) :] if tail else text[: limit - len(marker)] + marker


def _read_excerpt(stream, limit, *, tail=False):
    if limit <= 0:
        return ""
    # Bound bytes read, including for non-ASCII output. Retain stderr's suffix.
    size = stream.seek(0, os.SEEK_END)
    count = limit * 4
    stream.seek(max(0, size - count) if tail else 0)
    text = stream.read(count).decode("utf-8", errors="replace")
    if size > count:
        text = "...[truncated]...\n" + text if tail else text + "\n...[truncated]..."
    return truncate_text(text, limit, tail=tail)


def iter_test_results(
    code,
    cases,
    *,
    timeout=10,
    memory_limit_mb=1024,
    output_limit_mb=8,
    diagnostic_chars=1024,
    total_timeout=None,
    cancel_event=None,
    progress_callback=None,
):
    """Yield bounded diagnostics per case, without retaining a suite's full output.

    Each case has a fresh process and directory. total_timeout bounds the entire
    suite's execution time; a budget exhaustion is not a wrong-answer verdict.
    This runner provides resource limits, NOT filesystem/network isolation.
    """
    if timeout <= 0 or memory_limit_mb < 1 or output_limit_mb < 1 or diagnostic_chars < 0:
        raise ValueError("Timeout and resource limits must be positive")
    if total_timeout is not None and total_timeout <= 0:
        raise ValueError("total_timeout must be positive")
    if len(cases["inputs"]) != len(cases["outputs"]):
        raise ValueError("Expected aligned inputs and outputs")
    output_checker = None
    if progress_callback is not None:
        progress_callback(phase="checker_setup", evaluated=0)
    if "checker" in cases:
        from examples.bytedance_codecontests.checker import compile_checker, judge_output

        binary = compile_checker(cases["checker"])
        output_checker = lambda directory, **kwargs: judge_output(binary, directory, **kwargs)
    deadline = time.monotonic() + total_timeout if total_timeout is not None else math.inf
    fast_start = os.environ.get("CODECONTESTS_FAST_START") == "1"
    executable = judge_python()
    environment = isolated_environment(executable) if fast_start else ()
    for index, (stdin, expected) in enumerate(zip(cases["inputs"], cases["outputs"], strict=True)):
        if progress_callback is not None:
            progress_callback(phase="test", test_index=index, evaluated=index)
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Code execution cancelled")
        started = time.monotonic()
        remaining = deadline - started
        if remaining <= 0:
            return
        # Every test starts with fresh interpreter state and a fresh working directory.
        with tempfile.TemporaryDirectory(prefix="codecontests-") as work:
            directory = Path(work)
            solution = directory / "solution.py"
            solution.write_text(code, encoding="utf-8")
            (directory / "stdin").write_text(stdin, encoding="utf-8")
            with (
                (directory / "stdin").open("rb") as source,
                (directory / "stdout").open("w+b") as stdout,
                (directory / "stderr").open("w+b") as stderr,
            ):
                process = subprocess.Popen(
                    [
                        executable,
                        "-I",
                        "-B",
                        *(["-S"] if fast_start else []),
                        str(_CHILD),
                        str(solution),
                        str(memory_limit_mb),
                        str(output_limit_mb),
                        str(math.ceil(timeout)),
                        *environment,
                    ],
                    cwd=work,
                    stdin=source,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                    env=CHILD_ENV,
                )
                try:
                    case_deadline = min(started + timeout, deadline)
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise CancelledError("Code execution cancelled")
                        wait_seconds = case_deadline - time.monotonic()
                        if wait_seconds <= 0:
                            status = "budget_exhausted" if deadline < started + timeout else "timeout"
                            break
                        try:
                            process.wait(timeout=min(0.05, wait_seconds))
                            status = "ok" if process.returncode == 0 else "runtime_error"
                            if process.returncode == -signal.SIGXCPU:
                                status = "timeout"
                            break
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    # Also clean up ordinary descendants that outlive their parent.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
                output_bytes = stdout.seek(0, os.SEEK_END)
                error_bytes = stderr.seek(0, os.SEEK_END)
                if (
                    status != "budget_exhausted"
                    and process.returncode != 0
                    and max(output_bytes, error_bytes) >= output_limit_mb * 1024 * 1024
                ):
                    status = "output_limit"
                stdout.seek(0)
                actual = stdout.read(output_limit_mb * 1024 * 1024 + 1)
                checker_message = ""
                if status == "ok" and output_checker is not None:
                    if time.monotonic() >= deadline:
                        passed, status = False, "budget_exhausted"
                    else:
                        (directory / "stdin").write_text(stdin, encoding="utf-8")
                        (directory / "answer").write_text(expected, encoding="utf-8")
                        verdict = output_checker(directory, deadline=deadline, cancel_event=cancel_event)
                        passed, status, checker_message = verdict
                else:
                    try:
                        passed = status == "ok" and actual.decode("utf-8").split() == expected.split()
                    except UnicodeDecodeError:
                        passed = False
                if status == "ok" and not passed:
                    status = "wrong_answer"
                # Hide host-specific temporary paths while preserving solution.py line numbers.
                error_text = _read_excerpt(stderr, diagnostic_chars, tail=True)
                error_text = error_text.replace(str(directory) + "/", "").replace(str(_CHILD), "runner.py")
                result = {
                    "index": index,
                    "passed": passed,
                    "status": status,
                    "returncode": process.returncode,
                    "seconds": time.monotonic() - started,
                    "input": truncate_text(stdin, diagnostic_chars),
                    "expected": truncate_text(expected, diagnostic_chars),
                    "stdout": _read_excerpt(stdout, diagnostic_chars),
                    "stderr": error_text,
                    "checker_message": truncate_text(checker_message, diagnostic_chars),
                }
        # Close descriptors and remove the directory before yielding (including early-stop callers).
        if progress_callback is not None:
            progress_callback(phase="test_complete", evaluated=index + 1, last_status=status)
        yield result
        if status == "budget_exhausted":
            return
