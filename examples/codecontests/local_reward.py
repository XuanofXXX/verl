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
"""Node-local CPU rewards, bounded across Ray processes; not a security sandbox."""

import fcntl
import json
import os
import time
from concurrent.futures import CancelledError
from contextlib import contextmanager
from pathlib import Path

from examples.codecontests.local_scoring import evaluate, extract_code
from examples.codecontests.time_limits import test_timeout

# All tool/reward workers sharing this directory must use the same limit.
# Configure the same value in every local tool/reward worker before importing this module.
# /tmp is node-local, not dolphinfs.
LOCAL_CONCURRENCY = int(os.environ.get("CODECONTESTS_LOCAL_CONCURRENCY", "32"))
if LOCAL_CONCURRENCY < 1:
    raise ValueError("CODECONTESTS_LOCAL_CONCURRENCY must be a positive integer")
SLOT_DIRECTORY = Path(f"/tmp/verl-codecontests-{os.getuid()}")


@contextmanager
def evaluation_slot(directory=SLOT_DIRECTORY, concurrency=LOCAL_CONCURRENCY, queue_timeout=600, cancel_event=None):
    """Hold one flock for an entire answer; kernel releases it if its owner dies.

    Never unlink slot files: replacing an inode would allow two owners of the
    same logical slot. Independent opens also serialize threads in one process.
    """
    if concurrency < 1 or queue_timeout <= 0:
        raise ValueError("Concurrency and queue timeout must be positive")
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    deadline = time.monotonic() + queue_timeout
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError("Code execution cancelled while queued")
        for index in range(concurrency):
            slot = (directory / f"slot-{index}.lock").open("a")
            try:
                try:
                    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                try:
                    yield
                finally:
                    fcntl.flock(slot, fcntl.LOCK_UN)
                return
            finally:
                slot.close()
        if time.monotonic() >= deadline:
            raise TimeoutError("CodeContests local evaluator queue timed out; this is not a zero reward")
        time.sleep(0.05)


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source != "codecontests":
        raise ValueError(f"Unexpected data source: {data_source}")
    cases = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    if not cases.get("inputs") or len(cases["inputs"]) != len(cases.get("outputs", [])):
        raise ValueError("Expected nonempty, aligned inputs and outputs")
    if (extra_info or {}).get("requires_checker") and not cases.get("checker"):
        raise ValueError("This record requires a checker; refusing token-comparison fallback")
    code = extract_code(solution_str)
    if code is None:
        return {
            "score": 0.0,
            "acc": 0.0,
            "passed": 0,
            "total": len(cases["inputs"]),
            "timeouts": 0,
            "runtime_errors": 0,
            "evaluated": 0,
            "failure_reason": "no_final_code",
            "first_failure": "null",
            "queue_seconds": 0.0,
        }
    started = time.monotonic()
    with evaluation_slot():
        queue_seconds = time.monotonic() - started
        result = evaluate(code, cases, timeout=test_timeout(cases, 10), memory_limit_mb=1024, stop_on_failure=True)
    result["queue_seconds"] = queue_seconds
    return result
