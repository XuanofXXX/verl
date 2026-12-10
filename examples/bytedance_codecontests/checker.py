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
"""Compile and run dataset testlib checkers; resource limits, not a security sandbox."""

import fcntl
import functools
import hashlib
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from concurrent.futures import CancelledError
from pathlib import Path

from examples.codecontests.judge_python import CHILD_ENV, judge_python

TESTLIB_COMMIT = "1e4e8a24c79c6bad3becbdb5a332ffc352b7d5dd"
DEFAULT_TESTLIB = Path(__file__).resolve().parents[2] / "data/codecontestsplus_runtime/testlib.h"


class CheckerError(RuntimeError):
    """The dataset checker ran but could not return a valid verdict."""


def _run(command, directory, *, timeout, memory_mb=256, output_mb=1, cancel_event=None, env=None):
    """Bound CPU, address space, output and wall time; reap the entire process group."""
    with tempfile.TemporaryFile() as log:
        process = subprocess.Popen(
            [
                judge_python(),
                "-I",
                "-B",
                "-S",
                str(Path(__file__).resolve().with_name("_checker_child.py")),
                str(memory_mb),
                str(output_mb),
                str(max(1, math.ceil(timeout))),
                *map(str, command),
            ],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            env=env if env is not None else {**os.environ, "VERL_SKIP_RUNTIME_CACHE_ISOLATION": "1"},
        )
        deadline = time.monotonic() + timeout
        try:
            while process.poll() is None:
                if cancel_event is not None and cancel_event.is_set():
                    raise CancelledError("Checker cancelled")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Checker process exceeded its time limit")
                try:
                    process.wait(timeout=min(remaining, 0.05))
                except subprocess.TimeoutExpired:
                    pass
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        log.seek(0)
        return process.returncode, log.read(4096).decode("utf-8", errors="replace")


@functools.lru_cache(maxsize=8)
def _compiler_config(compiler):
    executable = shutil.which(compiler)
    if executable is None:
        raise RuntimeError(f"C++ compiler not found: {compiler}")
    version = subprocess.check_output([executable, "--version"], timeout=10)
    flags = ["-std=c++17", "-O2", "-DWA_EXIT_CODE=101", "-DPE_EXIT_CODE=102", "-DDIRT_EXIT_CODE=102"]
    # Pin this compiler's C++ runtime ahead of a host LD_LIBRARY_PATH that may
    # start with an older system libstdc++. Each worker compiles into local /tmp.
    library = subprocess.check_output([executable, "-print-file-name=libstdc++.so.6"], timeout=10).decode().strip()
    if Path(library).is_file():
        flags.append(f"-Wl,--disable-new-dtags,-rpath,{Path(library).resolve().parent}")
    return executable, flags, version


def _compatible_header(header):
    # Generated checkers also mix int and long long bounds (e.g. 0, 10^18).
    # Exact forwarding overloads disambiguate signed/unsigned testlib APIs
    # without narrowing 64-bit bounds or changing range validation.
    signature = b'long long readLong(long long minv, long long maxv, const std::string &variableName = "");'
    overload = b"""
    long long readLong(int minv, int maxv, const std::string &variableName = "") {
        return readLong((long long) minv, (long long) maxv, variableName);
    }
    long long readLong(int minv, long long maxv, const std::string &variableName = "") {
        return readLong((long long) minv, maxv, variableName);
    }
    long long readLong(long long minv, int maxv, const std::string &variableName = "") {
        return readLong(minv, (long long) maxv, variableName);
    }
"""
    if signature not in header:
        raise RuntimeError("Unsupported testlib header; install the pinned version")
    return header.replace(signature, signature + overload, 1)


def _apply_checker_errata(source: str) -> str:
    """Validate candidate witnesses before reporting a contradiction with the jury."""
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest == "aea382481091a9c0e1c6a917eb0790142cd445799c553d126d2f8ca0ba4d43f4":  # 435_E Special Graph
        start = source.index("        // If judge claimed no solution")
        end = source.index("        // Proceed to validate", start)
        jury_check = source[start:end]
        accept = '        quitf(_ok, "Correct coloring");'
        source = (source[:start] + source[end:]).replace(accept, jury_check + accept)
    elif digest == "c66cea566dd287ebc157e54a0f6279cf09c20a879475539fda337cf6da23ce9a":  # 1476_E Pattern Matching
        start = source.index('if (jury_verdict == "NO")')
        end = source.index(" else {", start)
        jury_check = source[start:end]
        # Keep the permutation validation block for every contestant YES.
        source = source[:start] + source[end + len(" else ") :]
        accept = 'quitf(_ok, "Contestant\'s solution is correct");'
        source = source.replace(accept, jury_check + "\n            " + accept)
    elif digest == "8914f4b5df07bb9d985f46f50883d49a83890d072916d9782f53ed6f8df5ed12":  # 28_A Bender Problem
        source = source.replace("if (jurySaysYes)", 'if (jurySaysYes || partFirstToken == "YES")')
        start = source.index('        else if (partFirstToken == "YES")')
        end = source.index("        else {", start)
        source = source[:start] + source[end:]
        accept = 'quitf(_ok, "Correct solution");'
        jury_check = 'if (!jurySaysYes) quitf(_fail, "Participant found a solution while jury claims none exists");'
        source = source.replace(accept, jury_check + "\n        " + accept)
    return source


def compile_checker(source):
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Expected nonempty checker C++ source")
    source = _apply_checker_errata(source)
    header = Path(os.environ.get("CODECONTESTS_TESTLIB", DEFAULT_TESTLIB)).resolve()
    if not header.is_file():
        raise RuntimeError(f"Missing {header}; run python -m examples.bytedance_codecontests.setup_testlib")
    header_bytes = _compatible_header(header.read_bytes())
    compiler, flags, version = _compiler_config(os.environ.get("CXX", "g++"))
    digest = hashlib.sha256(
        source.encode() + header_bytes + compiler.encode() + version + repr(flags).encode()
    ).hexdigest()
    root = Path(os.environ.get("CODECONTESTS_CHECKER_CACHE", f"/tmp/verl-ccplus-checkers-{os.getuid()}"))
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    binary = (root / digest).resolve()
    with (root / f"{digest}.lock").open("a") as lock:
        deadline = time.monotonic() + 120
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Timed out waiting for checker compilation") from None
                time.sleep(0.05)
        if not binary.is_file():
            with tempfile.TemporaryDirectory(dir=root) as work:
                directory = Path(work).resolve()
                (directory / "checker.cpp").write_text(source)
                (directory / "testlib.h").write_bytes(header_bytes)
                status, message = _run(
                    [compiler, *flags, "checker.cpp", "-o", "checker"],
                    directory,
                    timeout=60,
                    memory_mb=2048,
                    output_mb=32,
                )
                if status != 0:
                    raise RuntimeError(f"Checker compilation failed ({status}): {message}")
                (directory / "checker").replace(binary)
    return binary


def judge_output(binary, directory, *, deadline=math.inf, cancel_event=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return False, "budget_exhausted", ""
    try:
        status, message = _run(
            [binary, "stdin", "stdout", "answer"],
            directory,
            timeout=min(5, remaining),
            env=CHILD_ENV,
            cancel_event=cancel_event,
        )
    except TimeoutError:
        if remaining <= 5:
            return False, "budget_exhausted", ""
        raise CheckerError("Checker timed out; refusing to assign a wrong-answer reward") from None
    if status == 0:
        return True, "ok", message
    if status in (101, 102):  # Explicit testlib WA / PE; loader exit 1/2 is NOT a verdict
        return False, "wrong_answer", message
    error = f"Checker failed ({status}); this is not a wrong answer: {message}"
    # Loader and launcher failures can affect every problem on the node.
    if status in (1, 2, 126, 127):
        raise RuntimeError(error)
    raise CheckerError(error)
