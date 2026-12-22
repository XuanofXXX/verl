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

import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from examples.codecontests.local_runner import iter_test_results
from examples.codecontests.multiturn_reward import compute_score
from examples.codecontests.prepare_data import convert_problem, prepare
from verl.tools.tool_registry import initialize_tools_from_config

ROOT = Path(__file__).resolve().parents[3]


def problem():
    return {
        "name": "test",
        "description": "public statement",
        "input_file": "",
        "output_file": "",
        "time_limit": None,
        "public_tests": {"input": ["public"], "output": ["a"]},
        "private_tests": {"input": ["secret"], "output": ["b"]},
        "generated_tests": {"input": ["generated"], "output": ["c"]},
        "solutions": {"solution": ["reference code"]},
    }


def make_tool(**overrides):
    tool = initialize_tools_from_config(ROOT / "examples/codecontests/tools.yaml")[0]
    for key, value in overrides.items():
        setattr(tool, key, value)
    return tool


def test_conversion_and_parquet_keep_hidden_tests_out_of_tool(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    pq.write_table(pa.Table.from_pylist([problem()]), raw / "train-00000-of-00001.parquet")
    prepare(tmp_path / "prepared", ["train"], 0, raw, multi_turn=True)
    row = pq.read_table(tmp_path / "prepared/train.parquet").to_pylist()[0]
    visible = json.dumps([row["prompt"], row["extra_info"]["tools_kwargs"]])
    assert "secret" not in visible and "generated" not in visible and "reference code" not in visible
    assert row["agent_name"] == "codecontests_tool_agent"
    assert json.loads(row["reward_model"]["ground_truth"])["inputs"] == ["public", "secret", "generated"]
    assert row["extra_info"]["test_counts"] == dict.fromkeys(["public_tests", "private_tests", "generated_tests"], 1)


@pytest.mark.parametrize(
    "code,status,error",
    [
        ("print('wrong')", "wrong_answer", ""),
        ("raise ValueError('important exception')", "runtime_error", "ValueError: important exception"),
        ("def broken(:", "runtime_error", "SyntaxError"),
        ("while True: pass", "timeout", ""),
        ("print('x' * (2 * 1024 * 1024))", "output_limit", ""),
    ],
)
def test_execution_diagnostics(code, status, error):
    [result] = list(
        iter_test_results(
            code,
            {"inputs": ["public\n"], "outputs": ["expected\n"]},
            timeout=0.5,
            output_limit_mb=1,
            diagnostic_chars=180,
        )
    )
    assert result["status"] == status
    assert result["passed"] is False
    assert error in result["stderr"]
    assert len(result["stderr"]) <= 180 and len(result["stdout"]) <= 180
    assert "/tmp/" not in result["stderr"]
    if status == "wrong_answer":
        assert result["input"] == "public\n"
        assert result["expected"] == "expected\n"
        assert result["stdout"] == "wrong\n"


def test_traceback_keeps_exception_tail():
    [result] = list(
        iter_test_results(
            "def f(): f()\nf()",
            {"inputs": [""], "outputs": [""]},
            diagnostic_chars=200,
        )
    )
    assert "RecursionError" in result["stderr"]
    assert "truncated" in result["stderr"]


def test_successful_output_exactly_at_limit_is_accepted():
    [result] = list(
        iter_test_results(
            "import sys; sys.stdout.write('x' * (1024 * 1024))",
            {"inputs": [""], "outputs": ["x" * (1024 * 1024)]},
            output_limit_mb=1,
        )
    )
    assert result["status"] == "ok" and result["passed"]


def test_tool_runs_only_public_tests_and_zero_step_reward():
    async def drive():
        tool = make_tool()
        row = convert_problem(problem(), "train", 0, multi_turn=True)
        instance, _ = await tool.create(**row["extra_info"]["tools_kwargs"][tool.name])
        state = SimpleNamespace(extra_fields={})
        response, reward, _ = await tool.execute(instance, {"code": "print('a')"}, agent_data=state)
        await tool.release(instance)
        feedback = json.loads(response.text)
        assert feedback["all_passed"] and feedback["total"] == 1
        assert reward == 0 and not tool.instances
        assert state.extra_fields["codecontests_tool_calls"] == 1
        # Passing the public example must not imply full reward.
        result = compute_score(
            "codecontests",
            "ignored transcript",
            row["reward_model"]["ground_truth"],
            {"last_assistant_response": "```python\nprint('a')\n```"},
        )
        assert result["score"] == 0 and result["total"] == 3

    asyncio.run(drive())


def test_empty_public_tests_not_reported_as_pass():
    async def drive():
        tool = make_tool()
        instance, _ = await tool.create(create_kwargs={"public_tests": {"inputs": [], "outputs": []}})
        response, _, _ = await tool.execute(instance, {"code": "print(1)"})
        await tool.release(instance)
        assert json.loads(response.text)["status"] == "no_public_tests"

    asyncio.run(drive())


def test_tool_total_budget_and_invalid_arguments():
    async def drive():
        tool = make_tool(total_timeout=0.15, timeout=2)
        instance, _ = await tool.create(create_kwargs={"public_tests": {"inputs": ["", ""], "outputs": ["", ""]}})
        response, _, _ = await tool.execute(instance, {"code": "while True: pass"})
        feedback = json.loads(response.text)
        assert feedback["status"] == "budget_exhausted" and not feedback["all_passed"]
        assert feedback["evaluated"] < feedback["total"]
        response, _, _ = await tool.execute(instance, {"code": "print(1)", "tests": "hidden"})
        assert "Invalid arguments" in response.text
        await tool.release(instance)

    asyncio.run(drive())


def test_async_execution_does_not_block_and_cancels_worker(monkeypatch):
    async def drive():
        tool = make_tool()
        entered, stopped = threading.Event(), threading.Event()

        def blocking(code, public, cancel_event):
            entered.set()
            try:
                assert cancel_event.wait(timeout=5)
            finally:
                stopped.set()
            return {}, {}

        monkeypatch.setattr(tool, "_evaluate", blocking)
        instance, _ = await tool.create(create_kwargs={"public_tests": {"inputs": [""], "outputs": [""]}})
        task = asyncio.create_task(tool.execute(instance, {"code": "print(1)"}))
        assert await asyncio.to_thread(entered.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()
        await tool.release(instance)

    asyncio.run(drive())


def test_infrastructure_failure_marks_trajectory(monkeypatch):
    async def drive():
        tool = make_tool()

        def fail(*args):
            raise OSError("executor unavailable")

        monkeypatch.setattr(tool, "_evaluate", fail)
        instance, _ = await tool.create(create_kwargs={"public_tests": {"inputs": [""], "outputs": [""]}})
        state = SimpleNamespace(extra_fields={})
        with pytest.raises(OSError):
            await tool.execute(instance, {"code": "print(1)"}, agent_data=state)
        await tool.release(instance)
        assert state.extra_fields["codecontests_execution_error"]
        assert state.extra_fields["codecontests_execution_error_detail"] == "OSError: executor unavailable"
        with pytest.raises(RuntimeError, match="infrastructure.*OSError: executor unavailable"):
            compute_score("codecontests", "", {}, {**state.extra_fields, "last_assistant_response": ""})

    asyncio.run(drive())


def test_cancelling_real_execution_reaps_child(monkeypatch):
    import subprocess

    from examples.codecontests import local_runner

    async def drive():
        started = threading.Event()
        processes = []
        original_popen = subprocess.Popen

        def tracked_popen(*args, **kwargs):
            process = original_popen(*args, **kwargs)
            processes.append(process)
            started.set()
            return process

        monkeypatch.setattr(local_runner.subprocess, "Popen", tracked_popen)
        tool = make_tool(timeout=30, total_timeout=60)
        instance, _ = await tool.create(create_kwargs={"public_tests": {"inputs": [""], "outputs": [""]}})
        task = asyncio.create_task(tool.execute(instance, {"code": "while True: pass"}))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=3)
        assert processes and processes[0].poll() is not None
        await tool.release(instance)

    asyncio.run(drive())


@pytest.mark.parametrize(
    "submission",
    [
        "No final code",
        "```python\nprint(1)",
        "```python\nprint(1)\n```\nNew solution:\n```python\nprint(",
        '<tool_call>{"name":"run_codecontests_tests"}</tool_call>\n```python\nprint(1)\n```',
        "<think>```python\nprint(1)\n```",
    ],
)
def test_reward_never_falls_back_to_earlier_correct_code(submission):
    result = compute_score(
        "codecontests",
        "```python\nprint(1)\n```",
        {"inputs": [""], "outputs": ["1"]},
        {"last_assistant_response": submission},
    )
    assert result["score"] == 0


@pytest.mark.parametrize("data_source", ["codecontests", "livecodebench_v6"])
@pytest.mark.parametrize("suffix", ["", "</think> no final code", "</think><think>more work\n```python\nprint(1)\n```"])
def test_qwen_prompt_opened_thinking_cannot_submit_draft(monkeypatch, data_source, suffix):
    def unexpected_judge(*args, **kwargs):
        pytest.fail("A draft must not reach the execution backend")

    monkeypatch.setattr("examples.codecontests.local_reward.evaluate", unexpected_judge)
    monkeypatch.setattr("examples.codecontests.livecodebench_reward._run_judge", unexpected_judge)
    draft = "draft\n```python\nprint(1)\n```" + suffix
    result = compute_score(
        data_source,
        draft if data_source == "livecodebench_v6" else "earlier turn</think>" + draft,
        {"inputs": [""], "outputs": ["1"]},
        {"last_assistant_response": draft, "codecontests_tool_calls": 1},
        require_think_close=True,
        livecodebench_judge="unused",
    )
    assert result["score"] == result["acc"] == 0
    if data_source == "codecontests":
        assert result["failure_reason"] == "no_final_code"
        assert result["evaluated"] == 0 and result["tool_calls"] == 1


@pytest.mark.parametrize("thinking", [True, False])
def test_qwen_final_submission_reaches_both_judges(monkeypatch, thinking):
    def judge(path, code, cases):
        assert code == "print(1)"
        return True

    monkeypatch.setattr("examples.codecontests.livecodebench_reward._run_judge", judge)
    prefix = "draft\n```python\nprint(0)\n```\n</think>" if thinking else ""
    text = prefix + "\n```python\nprint(1)\n```"
    for source in ("codecontests", "livecodebench_v6"):
        result = compute_score(
            source,
            text,
            {"inputs": [""], "outputs": ["1"]},
            {"last_assistant_response": text},
            require_think_close=thinking,
            livecodebench_judge="unused",
        )
        assert result["score"] == result["acc"] == 1


def test_reward_requires_metadata_and_rejects_truncation():
    with pytest.raises(ValueError, match="agent_loop.yaml"):
        compute_score("codecontests", "", {})
    result = compute_score(
        "codecontests",
        "",
        {"inputs": [""], "outputs": ["1"]},
        {
            "last_assistant_response": "```python\nprint(1)\n```",
            "last_assistant_response_truncated": True,
        },
    )
    assert result["score"] == 0
