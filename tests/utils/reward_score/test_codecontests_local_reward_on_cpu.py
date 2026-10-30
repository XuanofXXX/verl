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
