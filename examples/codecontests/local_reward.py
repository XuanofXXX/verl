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
import hashlib
import json
import os
import time
import uuid
from concurrent.futures import CancelledError
from contextlib import contextmanager
from pathlib import Path

from examples.codecontests.diagnostics import HEARTBEAT_SECONDS, EvaluationDiagnostics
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
def _queue_ticket(directory):
    # Publish only after locking. A dead waiter's ticket can then be identified
    # by its unlocked inode, even after SIGKILL. Slot lock files stay permanent.
    key = uuid.uuid4().hex
    staging = directory / f".joining-{key}"
    with staging.open("x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ticket = directory / f"wait-{time.monotonic_ns():020d}-{key}"
        staging.rename(ticket)
        try:
            yield ticket
        finally:
            ticket.unlink(missing_ok=True)


def _first_waiter(ticket):
    for earlier in sorted(ticket.parent.glob("wait-*")):
        if earlier >= ticket:
            break
        try:
            with earlier.open() as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                earlier.unlink(missing_ok=True)
        except FileNotFoundError:
            continue
        except BlockingIOError:
            return False
    return True


def _try_slot(directory, concurrency):
    for index in range(concurrency):
        slot = (directory / f"slot-{index}.lock").open("a")
        try:
            fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            slot.close()
        except BaseException:
            slot.close()
            raise
        else:
            return index, slot
    return None


@contextmanager
def evaluation_slot(
    directory=SLOT_DIRECTORY, concurrency=LOCAL_CONCURRENCY, queue_timeout=600, cancel_event=None, metadata=None
):
    """Hold one flock for an entire answer; kernel releases it if its owner dies.

    Never unlink slot files: replacing an inode would allow two owners of the
    same logical slot. Independent opens also serialize threads in one process.
    """
    if concurrency < 1 or queue_timeout <= 0:
        raise ValueError("Concurrency and queue timeout must be positive")
    directory = Path(directory)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    diagnostics = EvaluationDiagnostics(metadata)
    deadline = time.monotonic() + queue_timeout
    next_report = time.monotonic() + HEARTBEAT_SECONDS
    with _queue_ticket(directory) as ticket:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError("Code execution cancelled while queued")
            acquired = _try_slot(directory, concurrency) if _first_waiter(ticket) else None
            if acquired is not None:
                index, slot = acquired
                # Closing this independent descriptor releases the flock, including on error.
                with slot:
                    ticket.unlink()
                    try:
                        diagnostics.start(slot, index)
                        yield diagnostics
                    except BaseException as error:
                        diagnostics.emit("failed", warning=True, error_type=type(error).__name__)
                        raise
                    finally:
                        diagnostics.stop(slot)
                return
            if time.monotonic() >= deadline:
                diagnostics.emit("queue_timeout", warning=True, concurrency=concurrency)
                diagnostics.holders(directory, concurrency)
                raise TimeoutError("CodeContests local evaluator queue timed out; this is not a zero reward")
            if time.monotonic() >= next_report:
                diagnostics.emit("waiting", warning=True, concurrency=concurrency)
                next_report = time.monotonic() + HEARTBEAT_SECONDS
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
            "execution_seconds": 0.0,
        }
    started = time.monotonic()
    info = extra_info or {}
    metadata = {key: str(info[key])[:200] for key in ("uid", "session_id", "index", "split") if key in info}
    metadata.update(
        scope="reward",
        fast_start=os.environ.get("CODECONTESTS_FAST_START") == "1",
        total=len(cases["inputs"]),
        case_id=hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()[:16],
        code_id=hashlib.sha256(code.encode()).hexdigest()[:16],
    )
    with evaluation_slot(metadata=metadata) as diagnostics:
        queue_seconds = time.monotonic() - started
        result = evaluate(
            code,
            cases,
            timeout=test_timeout(cases, 10),
            memory_limit_mb=1024,
            stop_on_failure=True,
            progress_callback=diagnostics.update,
        )
        diagnostics.update(phase="completed", evaluated=result["evaluated"], score=result["score"])
        result["execution_seconds"] = time.monotonic() - started - queue_seconds
    result["queue_seconds"] = queue_seconds
    return result
