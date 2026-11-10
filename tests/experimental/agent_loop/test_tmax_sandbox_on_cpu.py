# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Check Harbor result formatting and delegation without Docker or ME2B.

Execution, timeout cleanup and background-process lifetimes belong to the
selected Harbor environment. Real ME2B command interruption is covered by
benchmark/harbor_me2b/test_environment.py.
"""

import asyncio
import json
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from examples.tmax.sandbox import HarborSandbox


class LocalBackend:
    async def exec(self, command, timeout_sec):
        process = await asyncio.create_subprocess_exec(
            "bash",
            "-c",
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=os.environ | {"PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]},
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_sec)
        return SimpleNamespace(return_code=process.returncode, stdout=stdout.decode(), stderr=stderr.decode())


@pytest.fixture
def sandbox(tmp_path):
    env = HarborSandbox.__new__(HarborSandbox)
    env.environment = LocalBackend()
    env.paths = SimpleNamespace(trial_dir=tmp_path)
    env.command_timeout, env.output_chars = 10, 1024
    return env


@pytest.mark.asyncio
async def test_large_artifact_and_output_do_not_kill_command(sandbox, tmp_path):
    artifact = tmp_path / "artifact.bin"
    marker = tmp_path / "completed"
    code = (
        "import os, pathlib; "
        f"pathlib.Path({str(artifact)!r}).write_bytes(b'x' * (4 * 1024 * 1024)); "
        "os.write(1, b'a' * (4 * 1024 * 1024)); "
        "os.write(2, b'b' * (4 * 1024 * 1024)); "
        f"pathlib.Path({str(marker)!r}).touch()"
    )
    result = await sandbox.execute(shlex.join([sys.executable, "-c", code]))
    assert result["exit_code"] == 0 and not result["timed_out"]
    assert artifact.stat().st_size == 4 * 1024 * 1024 and marker.exists()
    assert result["stdout"] == "a" * 1024 and result["stderr"] == "b" * 1024
    assert result["stdout_truncated"] and result["stderr_truncated"]


@pytest.mark.asyncio
async def test_exit_status_and_short_output_are_preserved(sandbox):
    result = await sandbox.execute("printf 'hello'; printf 'error' >&2; exit 7")
    assert result["exit_code"] == 7 and result["stdout"] == "hello" and result["stderr"] == "error"
    assert not result["stdout_truncated"] and not result["stderr_truncated"]
    audit = json.loads((sandbox.paths.trial_dir / "commands.jsonl").read_text())
    assert audit["elapsed_sec"] > 0


@pytest.mark.asyncio
async def test_backend_timeout_is_audited_and_next_command_can_run(sandbox):
    sandbox.environment.exec = AsyncMock(
        side_effect=[TimeoutError(), SimpleNamespace(return_code=0, stdout="next\n", stderr="")]
    )
    result = await sandbox.execute("long command", timeout_sec=0.1)
    assert result["timed_out"] and result["exit_code"] == 124
    assert result["stdout"] == "" and "0.1s" in result["stderr"]
    audit = json.loads((sandbox.paths.trial_dir / "commands.jsonl").read_text())
    assert audit["timed_out"] and audit["command"] == "long command"
    sandbox.environment.exec.assert_awaited_once_with("long command", timeout_sec=0.1)
    assert (await sandbox.execute("echo next"))["stdout"] == "next\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code", [0, 7, 124, 137, 143, -15])
async def test_backend_exit_status_is_preserved_without_guessing_timeout(sandbox, exit_code):
    sandbox.environment.exec = AsyncMock(
        return_value=SimpleNamespace(return_code=exit_code, stdout="ready\n", stderr="")
    )
    result = await sandbox.execute("backend command")
    assert result["exit_code"] == exit_code and result["stdout"] == "ready\n"
    # Only a backend TimeoutError reports a deadline; exit 124 can be intentional.
    assert not result["timed_out"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command", ["sleep 30 & echo started", "pkill -f unique-target; echo survived", "kill -TERM $$"]
)
async def test_shell_commands_are_delegated_verbatim(sandbox, command):
    sandbox.environment.exec = AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="ok", stderr=""))
    await sandbox.execute(command, timeout_sec=60)
    sandbox.environment.exec.assert_awaited_once_with(command, timeout_sec=10)


@pytest.mark.asyncio
async def test_json_stdout_is_tool_output_not_a_control_message(sandbox):
    output = json.dumps({"exit_code": 0, "timed_out": False})
    sandbox.environment.exec = AsyncMock(return_value=SimpleNamespace(return_code=7, stdout=output, stderr=""))
    result = await sandbox.execute("printf json")
    assert result["stdout"] == output and result["exit_code"] == 7


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("connection lost"), asyncio.CancelledError()])
async def test_backend_failure_or_cancellation_is_audited_and_propagated(sandbox, error):
    sandbox.environment.exec = AsyncMock(side_effect=error)
    with pytest.raises(type(error)):
        await sandbox.execute("interrupted")
    audit = json.loads((sandbox.paths.trial_dir / "commands.jsonl").read_text())
    assert audit["error"] == type(error).__name__
    assert "exit_code" not in audit


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
async def test_invalid_command_timeout_is_rejected_before_execution(sandbox, timeout):
    sandbox.environment.exec = AsyncMock()
    with pytest.raises(ValueError, match="finite and positive"):
        await sandbox.execute("never execute", timeout_sec=timeout)
    sandbox.environment.exec.assert_not_awaited()
