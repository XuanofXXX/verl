"""Exercise the real sandbox command wrapper locally without Docker or ME2B."""

import asyncio
import json
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace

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
async def test_command_timeout_kills_descendants_and_remains_usable(sandbox, tmp_path):
    marker = tmp_path / "should-not-exist"
    result = await sandbox.execute(f"sleep 0.5; touch {shlex.quote(str(marker))}", timeout_sec=0.1)
    assert result["timed_out"] and result["exit_code"] == 124
    await asyncio.sleep(0.6)
    assert not marker.exists()
    assert (await sandbox.execute("echo next"))["stdout"] == "next\n"


@pytest.mark.asyncio
async def test_timeout_escalates_when_command_ignores_sigterm(sandbox):
    result = await sandbox.execute("trap '' TERM; echo ready; sleep 30", timeout_sec=2)
    assert result["stdout"].startswith("ready")
    assert result["exit_code"] == 137 and result["timed_out"]


@pytest.mark.asyncio
async def test_background_process_with_inherited_output_survives_return(sandbox, tmp_path):
    marker = tmp_path / "background-completed"
    release = tmp_path / "release"
    code = (
        "import pathlib, time; "
        f"release = pathlib.Path({str(release)!r}); deadline = time.monotonic() + 15; "
        "\nwhile not release.exists() and time.monotonic() < deadline: time.sleep(0.05)\n"
        f"print('still-running', flush=True); pathlib.Path({str(marker)!r}).touch()"
    )
    try:
        result = await asyncio.wait_for(
            sandbox.execute(shlex.join([sys.executable, "-c", code]) + " & echo started"), timeout=10
        )
        assert result["stdout"].startswith("started") and result["exit_code"] == 0
        assert not marker.exists()
    finally:
        release.touch()
    for _ in range(60):
        if marker.exists():
            break
        await asyncio.sleep(0.1)
    assert marker.exists()


@pytest.mark.asyncio
async def test_pkill_pattern_does_not_kill_command_harness(sandbox):
    # A unique target keeps this real pkill regression isolated from host jobs.
    from uuid import uuid4

    target = "tmax-pkill-" + uuid4().hex
    victim = await asyncio.create_subprocess_exec("bash", "-c", 'exec -a "$1" sleep 30', "bash", target)
    try:
        result = await sandbox.execute(f"pkill -f {shlex.quote(target)}; echo survived")
        assert result["exit_code"] == 0
        assert result["stdout"] == "survived\n"
        assert not result["timed_out"]
        assert await asyncio.wait_for(victim.wait(), timeout=5) == -15
        assert (await sandbox.execute("echo next"))["stdout"] == "next\n"
    finally:
        if victim.returncode is None:
            victim.kill()
        await victim.wait()


@pytest.mark.asyncio
async def test_shell_signal_is_returned_as_command_result(sandbox):
    result = await sandbox.execute("kill -TERM $$")
    assert result["exit_code"] == 143
    assert not result["timed_out"]
    assert (await sandbox.execute("printf '中文 \"quoted\"'"))["stdout"] == '中文 "quoted"'
