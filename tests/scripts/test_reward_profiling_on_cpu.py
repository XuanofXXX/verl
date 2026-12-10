"""Exercise the real HTTP client, training judges, checkpoint and Parquet export without GPUs."""

import builtins
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.hope import reward_profiling as profile

FAKE_SERVER = r"""
import sys
from aiohttp import web

name = sys.argv[sys.argv.index("--served-model-name") + 1]
port = int(sys.argv[sys.argv.index("--port") + 1])

async def models(request):
    return web.json_response({"data": [{"id": name}]})

async def complete(request):
    payload = await request.json()
    assert payload["model"] == name and payload["chat_template_kwargs"]["enable_thinking"]
    task, passed = payload["messages"][0]["content"].split()
    correct = r"\boxed{42}" if task == "math" else "```python\nprint(input())\n```"
    choices = [{"message": {"content": correct if i < int(passed) else "wrong"}, "finish_reason": "stop"}
               for i in range(payload["n"])]
    choices[-1]["finish_reason"] = "length"
    return web.json_response({"choices": choices, "usage": {"completion_tokens": 17001}})

app = web.Application()
app.router.add_get("/v1/models", models)
app.router.add_post("/v1/chat/completions", complete)
web.run_app(app, host="127.0.0.1", port=port)
"""


@pytest.mark.parametrize("task", ["math", "codecontests"])
def test_profile_and_resume(tmp_path, task):
    model = tmp_path / "mock-model"
    model.mkdir()
    (model / "config.json").write_text('{"text_config":{"num_experts":256}}')
    fake = tmp_path / "vllm/entrypoints/cli"
    fake.mkdir(parents=True)
    (tmp_path / "vllm/__init__.py").touch()
    (fake / "main.py").write_text(FAKE_SERVER)
    truth = "42" if task == "math" else json.dumps({"inputs": ["1", "2"], "outputs": ["1", "2"]})
    rows = [
        {
            "data_source": "math_dapo" if task == "math" else task,
            "prompt": [{"role": "user", "content": f"{task} {passed}"}],
            "reward_model": {"ground_truth": truth},
            "extra_info": {"index": i},
        }
        for i, passed in enumerate([0, 2, 1, 1, 2])
    ]
    data = tmp_path / "input.parquet"
    pq.write_table(pa.Table.from_pylist(rows), data, row_group_size=2)
    output = tmp_path / "out"
    root = Path(profile.__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path), str(root)]))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = [
        sys.executable,
        profile.__file__,
        task,
        str(model),
        "--data",
        str(data),
        "--output-dir",
        str(output),
        "--port",
        str(port),
        "--samples",
        "2",
        "--limit",
        "4",
    ]
    subprocess.run(cmd, env=env, check=True, timeout=120)
    ranked = pq.read_table(output / "train.parquet").to_pylist()
    assert [r["extra_info"]["index"] for r in ranked] == [2, 3, 0]
    assert [r["pass_rate"] for r in ranked] == [0.5, 0.5, 0.0]
    assert all(r["mean_response_length"] == 8500.5 and r["truncated_count"] == 1 for r in ranked)
    failure = "no_final_code_count" if task == "codecontests" else "wrong_answer_count"
    assert [r[failure] for r in ranked] == [1, 1, 2]
    summary = json.loads((output / "summary.json").read_text())
    assert summary["removed_perfect"] == 1
    diag = summary["diagnostics_before_filtering"]
    assert (diag["prompts"], diag["answers"], diag["truncated_count"], diag[failure]) == (4, 8, 4, 4)
    assert diag["mean_response_length"] == 8500.5
    assert [b["prompts"] for b in summary["histogram"]] == [1, 2]
    assert (output / "pass_rate_histogram.png").read_bytes().startswith(b"\x89PNG")
    journal = output / "results.jsonl"
    lines = journal.read_bytes().splitlines(keepends=True)
    assert len(lines) == 4
    expected = {
        "row",
        "passed",
        "samples",
        "pass_rate",
        "mean_response_length",
        "truncated_count",
        "wrong_answer_count",
    }
    if task == "codecontests":
        expected.update({"no_final_code_count", "timeout_count", "runtime_error_count", "other_failure_count"})
    assert all(set(json.loads(line)) == expected for line in lines)
    journal.write_bytes(b"".join(lines[:3]) + b'{"row":')
    subprocess.run(cmd, env=env, check=True, timeout=120)
    assert journal.read_bytes().splitlines(keepends=True) == lines
    changed = subprocess.run([*cmd, "--samples", "3"], env=env, capture_output=True, timeout=30)
    assert changed.returncode and b"configuration changed" in changed.stderr


def test_all_perfect(tmp_path):
    profile.export_results(pa.table({"id": [1]}), {0: {"passed": 4, "pass_rate": 1.0}}, 4, tmp_path, "math")
    result = pq.read_table(tmp_path / "train.parquet")
    assert len(result) == 0 and "pass_rate" in result.column_names
    assert json.loads((tmp_path / "summary.json").read_text())["kept"] == 0


@pytest.mark.parametrize("argument", ["model", "--data", "--output-dir"])
def test_reject_relative_paths(monkeypatch, tmp_path, argument, capsys):
    argv = ["profiling", "math", str(tmp_path), "--data", str(tmp_path), "--output-dir", str(tmp_path)]
    argv[2 if argument == "model" else argv.index(argument) + 1] = "relative"
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        profile.parse_args()
    assert "expected an absolute path" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("script", "task"),
    [
        ("math/qwen35/data_profiling.sh", "math"),
        ("code_contests/qwen35/profiling.sh", "codecontests"),
    ],
)
def test_afo_shell_defaults(tmp_path, script, task):
    # Run the actual shell and argument parser, stopping before model startup.
    source = Path(profile.__file__).resolve()
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(f'#!/bin/bash\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    entry = tmp_path / "scripts/hope/reward_profiling.py"
    entry.parent.mkdir(parents=True)
    entry.write_text(
        "import json, runpy\n"
        f"args = runpy.run_path({str(source)!r})['parse_args']()\n"
        "print(json.dumps(vars(args), default=str))\n"
    )
    env = {
        "PATH": os.environ["PATH"],
        "VERL_DIR": str(tmp_path),
        "VERL_OUTPUT_DIR": str(tmp_path / "queue-output"),
        "AFO_APPID": "job123",
    }
    cmd = ["bash", str(source.parent / script)]
    args = json.loads(subprocess.check_output(cmd, cwd=tmp_path, env=env))
    assert args["task"] == task
    assert Path(args["model"]).is_absolute() and Path(args["model"]).name == "Qwen3.5-35B-A3B"
    assert (args["samples"], args["tp"], args["dp"], args["ep"]) == (16, 4, 2, "auto")
    assert (args["initial_samples"], args["concurrency"]) == ((4, 96) if task == "math" else (16, 16))
    assert Path(args["output_dir"]) == tmp_path / "queue-output/reward_profiling" / f"{task}_job123"

    env.update(ROLLOUT_N="8", PROFILE_CONCURRENCY="3", ROLLOUT_TP="2", PROFILE_OUTPUT_DIR=str(tmp_path / "resume"))
    args = json.loads(subprocess.check_output(cmd, cwd=tmp_path, env=env))
    assert (args["samples"], args["concurrency"], args["tp"]) == (8, 3, 2)
    assert args["output_dir"] == str(tmp_path / "resume")


@pytest.mark.parametrize(
    ("config", "moe"),
    [
        ({"text_config": {"num_experts": 256}}, True),
        ({"num_local_experts": 8}, True),
        ({"text_config": {"model_type": "qwen3_5_text"}}, False),
    ],
)
def test_vllm_rollout_flags(tmp_path, monkeypatch, config, moe):
    (tmp_path / "config.json").write_text(json.dumps(config))
    for key in (
        "ROLLOUT_MAX_NUM_SEQS",
        "ROLLOUT_SCHEDULING_POLICY",
        "MAX_PROMPT_LENGTH",
        "MAX_RESPONSE_LENGTH",
        "LOG_PROB_MICRO_BATCH_SIZE_PER_GPU",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["profile", "math", str(tmp_path), "--data", str(tmp_path), "--tp", "4", "--dp", "2", "--ep", "auto"],
    )
    args = profile.parse_args()
    cmd = profile.server_command(args, "test")
    assert ("--enable-expert-parallel" in cmd) == moe
    assert profile.expert_parallel_size(args) == (8 if moe else 1)
    assert "--enable-prefix-caching" in cmd and "--enable-chunked-prefill" in cmd
    for key, expected in {
        "--tensor-parallel-size": "4",
        "--data-parallel-size": "2",
        "--data-parallel-size-local": "2",
        "--max-num-seqs": "384",
        "--max-num-batched-tokens": "20480",
        "--scheduling-policy": "priority",
        "--dtype": "bfloat16",
    }.items():
        assert cmd[cmd.index(key) + 1] == expected
    args.ep = "4"
    with pytest.raises(ValueError, match="EP must"):
        profile.server_command(args, "test")


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("wrong_answer", "wrong_answer"),
        ("timeout", "timeout"),
        ("runtime_error", "runtime_error"),
        ("output_limit", "runtime_error"),
        ("budget_exhausted", "other_failure"),
    ],
)
def test_code_failure_reason(monkeypatch, reason, expected):
    from examples.codecontests import local_reward

    monkeypatch.setattr(local_reward, "compute_score", lambda *args: {"acc": 0, "failure_reason": reason})
    row = {"data_source": "codecontests", "reward_model": {"ground_truth": {}}}
    assert profile.judge("codecontests", row, "answer") == expected


def test_legacy_rows_have_unknown_diagnostics(tmp_path):
    records = {
        0: {"passed": 0, "pass_rate": 0.0},
        1: {"passed": 1, "pass_rate": 0.5, "mean_response_length": 123, "truncated_count": 1, "wrong_answer_count": 1},
    }
    profile.export_results(pa.table({"id": [0, 1]}), records, 2, tmp_path, "math")
    ranked = pq.read_table(tmp_path / "train.parquet")
    assert ranked["mean_response_length"].to_pylist() == [123, None]
    assert ranked["truncated_count"].to_pylist() == [1, None]
    diag = json.loads((tmp_path / "summary.json").read_text())["diagnostics_before_filtering"]
    assert diag == {
        "prompts": 1,
        "answers": 2,
        "mean_response_length": 123,
        "truncated_count": 1,
        "wrong_answer_count": 1,
    }


def test_adaptive_confirmation_resume_and_ranking(tmp_path, monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    args = SimpleNamespace(initial_samples=4, samples=16, concurrency=1, output_dir=tmp_path, port=8000, base_url=None)
    table = pa.table({"id": [0, 1, 2, 3, 4]})
    journal = tmp_path / "results.jsonl"
    journal.write_text(json.dumps({"row": 0, "passed": 5, "samples": 16, "pass_rate": 5 / 16}) + "\n")
    calls = []

    @asynccontextmanager
    async def serve(*_):
        yield "fake"

    async def sample(session, model, args, row, n):
        i = row["id"]
        calls.append((i, n))
        if calls == [(1, 4), (2, 4), (2, 12)]:
            raise RuntimeError("interrupted during confirmation")
        passed = {1: 3, 2: 4 if n == 4 else 5, 3: n, 4: 0}[i]
        return dict(
            passed=passed,
            samples=n,
            pass_rate=passed / n,
            mean_response_length=100 if n == 4 else 200,
            truncated_count=1,
            wrong_answer_count=n - passed,
        )

    monkeypatch.setattr(profile, "serve", serve)
    monkeypatch.setattr(profile, "sample", sample)
    records = profile.read_records(args, len(table), journal)
    with pytest.raises(builtins.ExceptionGroup):
        asyncio.run(profile.profile(args, table, records, journal))
    records = profile.read_records(args, len(table), journal)
    assert set(records) == {0, 1}
    asyncio.run(profile.profile(args, table, records, journal))
    assert calls == [(1, 4), (2, 4), (2, 12), (2, 12), (3, 4), (3, 12), (4, 4)]
    records = profile.read_records(args, len(table), journal)
    profile.export_results(table, records, 16, tmp_path, "math")
    ranked = pq.read_table(tmp_path / "train.parquet")
    assert ranked["id"].to_pylist() == [1, 2, 0, 4]
    assert ranked["samples"].to_pylist() == [4, 16, 16, 4]
    assert ranked["pass_rate"].to_pylist() == [0.75, 9 / 16, 5 / 16, 0]
    assert ranked["mean_response_length"].to_pylist() == [100, 175, None, 100]
    assert ranked["truncated_count"].to_pylist() == [1, 2, None, 1]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["removed_perfect"] == 1
    assert summary["total_answers"] == 56
    assert summary["diagnostics_before_filtering"]["mean_response_length"] == 160
    assert [b["pass_rate"] for b in summary["histogram"] if b["prompts"]] == [0, 5 / 16, 9 / 16, 0.75]


def test_checker_error_quarantine_resume_and_export(tmp_path, monkeypatch):
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace

    from examples.bytedance_codecontests import checker

    args = SimpleNamespace(initial_samples=2, samples=2, concurrency=1, output_dir=tmp_path, port=8000, base_url=None)
    table = pa.table({"id": [0, 1, 2], "extra_info": [{"index": i, "name": str(i)} for i in range(3)]})
    journal = tmp_path / "results.jsonl"
    calls = []

    @asynccontextmanager
    async def serve(*_):
        yield "fake"

    async def sample(session, model, args, row, n):
        i = row["id"]
        calls.append(i)
        if i == 0:
            checker.judge_output(tmp_path / "checker", tmp_path)
        if i == 1 and calls.count(i) == 1:
            raise RuntimeError("Missing testlib header")
        return {"passed": i, "samples": n, "pass_rate": i / n}

    monkeypatch.setattr(checker, "_run", lambda *a, **kw: (3, "FAIL participant has better answer"))
    monkeypatch.setattr(profile, "serve", serve)
    monkeypatch.setattr(profile, "sample", sample)
    with pytest.raises(builtins.ExceptionGroup):
        asyncio.run(profile.profile(args, table, {}, journal))
    errors = tmp_path / "checker_errors.jsonl"
    entry = json.loads(errors.read_text())
    assert entry["row"] == 0 and entry["name"] == "0" and "better answer" in entry["error"]
    with errors.open("a") as stream:
        stream.write('{"row":')
    records = profile.read_records(args, len(table), journal)
    asyncio.run(profile.profile(args, table, records, journal))
    assert calls == [0, 1, 1, 2]
    assert set(profile.read_records(args, len(table), journal)) == {1, 2}
    profile.export_results(table, records, 2, tmp_path, "codecontests")
    assert pq.read_table(tmp_path / "train.parquet")["id"].to_pylist() == [1]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["excluded_checker_errors"] == summary["removed_perfect"] == summary["kept"] == 1
    assert summary["total_answers"] == 4
    assert [b["prompts"] for b in summary["histogram"]] == [0, 1]


def test_remote_server_and_split_reasoning(tmp_path, monkeypatch):
    import asyncio

    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def models(request):
        return web.json_response({"data": [{"id": "test-model", "max_model_len": 24576}]})

    attempts = 0

    async def complete(request):
        nonlocal attempts
        attempts += 1
        payload = await request.json()
        assert payload["model"] == "test-model" and payload["n"] == 2
        reasoning = None if attempts == 1 else "still thinking"
        return web.json_response(
            {
                "choices": [
                    {"finish_reason": "length", "message": {"content": None, "reasoning": reasoning}},
                    {"finish_reason": "stop", "message": {"content": "final", "reasoning_content": "work"}},
                ],
                "usage": {"completion_tokens": 20},
            }
        )

    def judge(task, row, answer):
        assert answer in ("still thinking", "work</think>final")
        return "passed" if answer.endswith("final") else "wrong_answer"

    async def check():
        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/chat/completions", complete)
        async with TestServer(app) as server:
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "profile",
                    "math",
                    str(tmp_path / "test-model"),
                    "--data",
                    str(tmp_path),
                    "--base-url",
                    str(server.make_url("/v1/")),
                ],
            )
            args = profile.parse_args()
            async with aiohttp.ClientSession(args.base_url) as session:
                async with profile.serve(args, session) as name:
                    result = await profile.sample(session, name, args, {"prompt": []}, 2)
                    assert attempts == 2
                    assert result["passed"] == result["truncated_count"] == 1
                args.served_model = "other"
                with pytest.raises(ValueError, match="available models"):
                    async with profile.serve(args, session):
                        pytest.fail("unexpected model accepted")

    monkeypatch.setattr(profile, "judge", judge)
    monkeypatch.delenv("PROFILE_SERVED_MODEL", raising=False)
    asyncio.run(check())


def test_multiple_endpoints_share_work_and_recover_confirmation(tmp_path, monkeypatch):
    import asyncio
    from collections import Counter

    import aiohttp
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    calls = []

    def app(name):
        async def models(request):
            return web.json_response({"data": [{"id": "model"}]})

        async def complete(request):
            data = await request.json()
            i = data["messages"][0]["content"]
            n = data["n"]
            calls.append((name, i, n))
            await asyncio.sleep(0.01)
            answer = "pass" if i == "0" else "fail"
            return web.json_response(
                {
                    "choices": [{"message": {"content": answer}, "finish_reason": "stop"}] * n,
                    "usage": {"completion_tokens": n},
                }
            )

        server = web.Application()
        server.router.add_get("/v1/models", models)
        server.router.add_post("/v1/chat/completions", complete)
        return server

    async def check():
        async with TestServer(app("a")) as a, TestServer(app("b")) as b:
            urls = f"{a.make_url('/v1/')},{b.make_url('/')}"
            monkeypatch.setattr(
                sys,
                "argv",
                [
                    "profile",
                    "math",
                    str(tmp_path / "model"),
                    "--data",
                    str(tmp_path),
                    "--output-dir",
                    str(tmp_path),
                    "--base-url",
                    urls,
                    "--served-model",
                    "model",
                    "--concurrency",
                    "1",
                    "--initial-samples",
                    "4",
                    "--samples",
                    "16",
                ],
            )
            args = profile.parse_args()
            original = profile.request_completions
            failed = False

            async def simulate_outage(session, payload):
                nonlocal failed
                if payload["n"] == 12 and not failed:
                    await asyncio.sleep(0.1)
                    failed = True
                    raise aiohttp.ClientConnectionError("unavailable")
                return await original(session, payload)

            monkeypatch.setattr(profile, "request_completions", simulate_outage)
            table = pa.table({"prompt": [[{"role": "user", "content": str(i)}] for i in range(5)]})
            journal = tmp_path / "results.jsonl"
            records = {}
            await profile.profile(args, table, records, journal)
            assert profile.read_records(args, 5, journal) == records
            assert Counter(i for _, i, n in calls if n == 4) == Counter("01234")
            assert {server for server, _, _ in calls} == {"a", "b"}
            assert records[0]["passed"] == records[0]["samples"] == 16
            assert records[0]["initial_endpoint"] != records[0]["endpoint"]
            assert all(records[i]["samples"] == 4 for i in range(1, 5))

    monkeypatch.setattr(profile, "judge", lambda task, row, answer: "passed" if answer == "pass" else "wrong_answer")
    asyncio.run(check())
