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
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from examples.codecontests.local_reward import compute_score, evaluation_slot


@pytest.mark.parametrize("limit", [None, "48", "0", "invalid"])
def test_configured_default_slots_in_worker_process(limit):
    env = os.environ.copy()
    env.pop("CODECONTESTS_LOCAL_CONCURRENCY", None)
    if limit is not None:
        env["CODECONTESTS_LOCAL_CONCURRENCY"] = limit
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from examples.codecontests.local_reward import evaluation_slot; "
            "print(evaluation_slot.__wrapped__.__defaults__[1])",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if limit in ("0", "invalid"):
        assert result.returncode != 0
        assert "ValueError" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert int(result.stdout.strip()) == (32 if limit is None else 48)


@pytest.mark.parametrize("code,score", [("print(sum(map(int, input().split())))", 1), ("print(0)", 0)])
def test_training_reward_without_url(monkeypatch, code, score):
    monkeypatch.delenv("CODECONTESTS_SANDBOX_URL", raising=False)
    result = compute_score(
        "codecontests",
        f"```python\n{code}\n```",
        json.dumps({"inputs": ["19 23\n", "2 3\n"], "outputs": ["42", "5"]}),
    )
    assert result["score"] == score
    assert result["total"] == 2
    assert result["queue_seconds"] >= 0
    assert result["evaluated"] == (2 if score else 1)


def test_failure_after_tenth_case_still_gets_zero():
    result = compute_score(
        "codecontests",
        "```python\nprint(input())\n```",
        {"inputs": ["1"] * 11, "outputs": ["1"] * 10 + ["2"]},
    )
    assert result["score"] == 0
    assert result["passed"] == 10
    assert result["evaluated"] == 11


def test_missing_code_and_invalid_tests():
    assert compute_score("codecontests", "no code", {"inputs": [""], "outputs": ["1"]})["score"] == 0
    with pytest.raises(ValueError, match="aligned"):
        compute_score("codecontests", "no code", {"inputs": [""], "outputs": []})


def test_slots_bound_threads_and_release_after_error(tmp_path):
    def acquire():
        with evaluation_slot(tmp_path, concurrency=2, queue_timeout=0.1):
            pass

    with evaluation_slot(tmp_path, concurrency=2):
        # One occupied slot still leaves room for another answer.
        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(acquire).result(timeout=2)
        with evaluation_slot(tmp_path, concurrency=2):
            with ThreadPoolExecutor(max_workers=1) as pool:
                with pytest.raises(TimeoutError, match="not a zero reward"):
                    pool.submit(acquire).result(timeout=2)
    with pytest.raises(RuntimeError):
        with evaluation_slot(tmp_path, concurrency=1):
            raise RuntimeError("scoring failed")
    with evaluation_slot(tmp_path, concurrency=1, queue_timeout=0.1):
        pass


def test_slots_bound_processes_and_release_on_process_death(tmp_path):
    ready = tmp_path / "ready"
    code = """
import sys, time
from pathlib import Path
from examples.codecontests.local_reward import evaluation_slot
with evaluation_slot(Path(sys.argv[1]), concurrency=1):
    Path(sys.argv[2]).touch()
    time.sleep(30)
"""
    process = subprocess.Popen([sys.executable, "-c", code, str(tmp_path), str(ready)])
    try:
        import time

        deadline = time.monotonic() + 10
        while not ready.exists():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.02)
        with pytest.raises(TimeoutError, match="queue timed out"):
            with evaluation_slot(tmp_path, concurrency=1, queue_timeout=0.1):
                pass
    finally:
        process.kill()
        process.wait(timeout=5)
    with evaluation_slot(tmp_path, concurrency=1, queue_timeout=0.1):
        pass


@pytest.mark.parametrize(
    "code, reason", [("print('bad')", "wrong_answer"), ("raise ValueError('diagnostic test')", "runtime_error")]
)
def test_first_failure_diagnostics(code, reason):
    result = compute_score(
        "codecontests",
        f"```python\n{code}\n```",
        json.dumps({"inputs": ["hello\n", "later\n"], "outputs": ["ok\n", "ok\n"]}),
    )
    assert result["failure_reason"] == reason
    failure = json.loads(result["first_failure"])
    assert failure["index"] == 0 and failure["input"] == "hello\n"
    assert failure["expected"] == "ok\n"
    assert result["evaluated"] == 1
    if reason == "runtime_error":
        assert "ValueError: diagnostic test" in failure["stderr"]
    else:
        assert failure["stdout"] == "bad\n"


def test_short_evaluation_logs_only_release(tmp_path, caplog):
    with evaluation_slot(tmp_path, concurrency=1, metadata={"uid": "short"}):
        assert json.loads((tmp_path / "slot-0.lock").read_text())["uid"] == "short"
    events = [record.message for record in caplog.records if record.message.startswith("CodeContests evaluator ")]
    assert len(events) == 1
    assert events[0].startswith("CodeContests evaluator released ")
    assert '"queue_seconds"' in events[0] and '"execution_seconds"' in events[0]


def test_queue_timeout_reports_active_owner_and_clears_metadata(tmp_path, caplog):
    with evaluation_slot(tmp_path, concurrency=1, metadata={"uid": "owner", "session_id": 3}):
        with pytest.raises(TimeoutError):
            with evaluation_slot(tmp_path, concurrency=1, queue_timeout=0.01, metadata={"uid": "waiter"}):
                pass
        holders = [r.message for r in caplog.records if "evaluator slot_holder " in r.message]
        assert len(holders) == 1
        snapshot = json.loads(holders[0].split("evaluator slot_holder ")[1])
        assert snapshot["uid"] == "waiter"
        assert snapshot["holder"]["uid"] == "owner"
        assert snapshot["holder"]["session_id"] == 3
        assert snapshot["holder"]["pid"] == os.getpid()
    assert (tmp_path / "slot-0.lock").read_text() == ""


def test_progress_heartbeat_and_thread_cleanup(tmp_path, caplog, monkeypatch):
    import threading

    from examples.codecontests import diagnostics

    monkeypatch.setattr(diagnostics, "HEARTBEAT_SECONDS", 0.01)
    reported = threading.Event()
    original = diagnostics.EvaluationDiagnostics._heartbeat

    def heartbeat(self, slot):
        original(self, slot)
        snapshot = json.loads((tmp_path / "slot-0.lock").read_text())
        if snapshot.get("test_index") == 17 and snapshot["uid"] == "slow":
            reported.set()

    monkeypatch.setattr(diagnostics.EvaluationDiagnostics, "_heartbeat", heartbeat)
    with pytest.raises(RuntimeError, match="scoring failed"):
        with evaluation_slot(tmp_path, concurrency=1, metadata={"uid": "slow"}) as tracker:
            tracker.update(phase="test", test_index=17, evaluated=17)
            assert reported.wait(2)
            raise RuntimeError("scoring failed")
    assert "CodeContests evaluator progress " not in caplog.text
    assert not tracker.thread.is_alive()
    assert '"test_index": 17' in caplog.text
    assert "evaluator failed" in caplog.text and "evaluator released" in caplog.text
    with evaluation_slot(tmp_path, concurrency=1, queue_timeout=0.01):
        pass


def test_waiters_enter_in_order_and_reap_abandoned_ticket(tmp_path):
    import time

    order = []

    def enter(i):
        with evaluation_slot(tmp_path, concurrency=1, queue_timeout=5):
            order.append(i)

    # An unlocked ticket is what remains if a queued process dies.
    abandoned = tmp_path / "wait-00000000000000000000-abandoned"
    abandoned.touch()
    with ThreadPoolExecutor(max_workers=4) as pool:
        with evaluation_slot(tmp_path, concurrency=1):
            assert not abandoned.exists()
            futures = []
            for i in range(4):
                futures.append(pool.submit(enter, i))
                deadline = time.monotonic() + 3
                while len(list(tmp_path.glob("wait-*"))) != i + 1:
                    assert time.monotonic() < deadline
                    time.sleep(0.005)
        for future in futures:
            future.result(timeout=6)
    assert order == list(range(4))
    assert not list(tmp_path.glob("wait-*"))


@pytest.mark.parametrize("fast", ["0", "1"])
def test_solution_startup_preserves_imports_exit_and_fresh_state(monkeypatch, fast):
    from examples.codecontests.local_runner import iter_test_results

    monkeypatch.setenv("CODECONTESTS_FAST_START", fast)
    code = """import os, sys, fractions, numpy
assert sys.flags.isolated and len(sys.argv) == 1
assert not os.path.exists('previous')
open('previous', 'w').close()
print(fractions.Fraction(2, 4), numpy.sum([1, 2]))
exit(0)
"""
    cases = {"inputs": ["", ""], "outputs": ["1/2 3", "1/2 3"]}
    results = list(iter_test_results(code, cases))
    assert all(result["passed"] for result in results), results


@pytest.mark.parametrize("fast", ["0", "1"])
def test_judge_interpreter_applies_to_solution_and_checker_only(tmp_path, monkeypatch, fast):
    from examples.bytedance_codecontests import checker
    from examples.codecontests.local_runner import iter_test_results

    worker = sys.executable
    executable = tmp_path / "judge-python"
    executable.symlink_to(worker)
    monkeypatch.setenv("CODECONTESTS_PYTHON", str(executable))
    monkeypatch.setenv("CODECONTESTS_FAST_START", fast)
    cases = {"inputs": [""], "outputs": [str(executable)]}
    result = next(iter_test_results("import sys; print(sys.executable)", cases))
    assert result["passed"], result

    launches = []
    original = subprocess.Popen

    def record(command, *args, **kwargs):
        launches.append(command[0])
        return original(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", record)
    status, _ = checker._run(["/bin/true"], tmp_path, timeout=5)
    assert status == 0
    assert launches == [str(executable)]
    assert sys.executable == worker


def test_invalid_judge_interpreter_is_infrastructure_error(tmp_path, monkeypatch):
    from examples.codecontests.judge_python import judge_python

    monkeypatch.delenv("CODECONTESTS_PYTHON", raising=False)
    assert judge_python() == sys.executable
    monkeypatch.setenv("CODECONTESTS_PYTHON", "python")
    with pytest.raises(ValueError, match="absolute path"):
        judge_python()
    monkeypatch.setenv("CODECONTESTS_PYTHON", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="Cannot start"):
        judge_python()
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: b"2.7.18\0")
    with pytest.raises(RuntimeError, match="worker uses"):
        judge_python()
