import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from harbor.models.agent.context import AgentContext

from harbor_me2b.mini_swe_agent import HostMiniSweAgent


def result(stdout="", stderr="", code=0):
    return SimpleNamespace(stdout=stdout, stderr=stderr, return_code=code)


def deterministic_agent(tmp_path, commands):
    agent = HostMiniSweAgent(logs_dir=tmp_path, model_name="openai/test")
    agent.config["model"] = {
        "model_class": "deterministic",
        "model_name": "test",
        "outputs": [
            {"role": "assistant", "content": command, "extra": {"actions": [{"command": command}], "cost": 0}}
            for command in commands
        ],
    }
    agent._template_vars = dict(system="Linux", release="test", version="test", machine="x86_64")
    return agent


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["text", "tool"])
async def test_native_loop_and_usage(tmp_path, monkeypatch, mode):
    requests = []

    async def completion(request):
        requests.append(await request.json())
        command = "echo first" if len(requests) == 1 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
        message = {"role": "assistant", "content": f"```mswea_bash_command\n{command}\n```"}
        if mode == "tool":
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{len(requests)}",
                        "type": "function",
                        "function": {"name": "bash", "arguments": json.dumps({"command": command})},
                    }
                ],
            }
        return web.json_response(
            {
                "id": f"chat-{len(requests)}",
                "object": "chat.completion",
                "created": 1,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": message,
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completion)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    monkeypatch.setenv("HOST_SECRET_TEST", "must-not-enter-trajectory")
    # Reproduce shells that send localhost traffic through a proxy. The real
    # worker's HTTP client must still reach our local model endpoint.
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", ".lower.internal")
    monkeypatch.setenv("NO_PROXY", ".upper.internal")
    env = SimpleNamespace(
        exec=AsyncMock(
            side_effect=[
                result("Linux\nremote-release\nremote-version\nx86_64\n"),
                result("first\n", "error\n", 7),
                result("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\nDone\n"),
            ]
        )
    )
    agent = HostMiniSweAgent(
        logs_dir=tmp_path, model_name="openai/test", api_base=f"http://127.0.0.1:{port}/v1", mode=mode
    )
    context = AgentContext()
    try:
        await agent.setup(env)
        await asyncio.wait_for(agent.run("Test task", env, context), 30)
    finally:
        await runner.cleanup()
    assert len(requests) == 2
    assert ("tools" in requests[0]) is (mode == "tool")
    assert "remote-release" in requests[0]["messages"][1]["content"]
    assert "first" in requests[1]["messages"][-1]["content"]
    assert "error" in requests[1]["messages"][-1]["content"]
    assert context.n_input_tokens == 20
    assert context.n_output_tokens == 10
    assert context.metadata["mini_exit_status"] == "Submitted"
    trajectory = (tmp_path / "mini-swe-agent.trajectory.json").read_text()
    assert "must-not-enter-trajectory" not in trajectory
    assert (tmp_path / "trajectory.json").exists()
    assert env.exec.await_args_list[1].kwargs["cwd"] is None
    assert env.exec.await_args_list[1].kwargs["timeout_sec"] == 120


@pytest.mark.asyncio
async def test_command_timeout_is_observation(tmp_path):
    agent = deterministic_agent(tmp_path, ["sleep 1000", "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"])
    env = SimpleNamespace(
        exec=AsyncMock(side_effect=[TimeoutError(), result("COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n")])
    )
    await agent.run("test", env, AgentContext())
    trajectory = json.loads((tmp_path / "mini-swe-agent.trajectory.json").read_text())
    assert "timed out" in trajectory["messages"][3]["content"]


@pytest.mark.asyncio
async def test_platform_error_propagates(tmp_path):
    agent = deterministic_agent(tmp_path, ["echo test"])
    env = SimpleNamespace(exec=AsyncMock(side_effect=ConnectionError("sandbox unavailable")))
    with pytest.raises(ConnectionError, match="sandbox unavailable"):
        await agent.run("test", env, AgentContext())
    assert (tmp_path / "mini-swe-agent.trajectory.json").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("during_model", [False, True])
async def test_cancel_reaps_worker_and_cancels_exec(tmp_path, monkeypatch, during_model):
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def execute(*args, **kwargs):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    commands = ["/sleep 1000"] if during_model else ["sleep 1000"]
    agent = deterministic_agent(tmp_path, commands)
    processes = []
    spawn = asyncio.create_subprocess_exec

    async def capture(*args, **kwargs):
        proc = await spawn(*args, **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture)
    task = asyncio.create_task(agent.run("test", SimpleNamespace(exec=execute), AgentContext()))
    if during_model:
        async with asyncio.timeout(20):
            while not (tmp_path / "mini-swe-agent.trajectory.json").exists():
                await asyncio.sleep(0.05)
    else:
        await asyncio.wait_for(started.wait(), 20)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10)
    assert processes[0].returncode is not None
    assert cancelled.is_set() is not during_model
    json.loads((tmp_path / "mini-swe-agent.trajectory.json").read_text())
