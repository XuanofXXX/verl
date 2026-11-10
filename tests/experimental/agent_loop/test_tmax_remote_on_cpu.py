"""Exercise the real subprocess transport without contacting ME2B."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from examples.tmax.remote_sandbox import RemoteHarborSandbox


@pytest.fixture
def sandbox(tmp_path):
    package = tmp_path / "benchmark/harbor_me2b"
    package.mkdir(parents=True)
    (package / "__init__.py").touch()
    (package / "training_worker.py").write_text("""
import json, os, signal, sys, time
from pathlib import Path
marker = Path(__file__).parents[2] / "closed"
def stop(*args):
    marker.touch()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
try:
    for line in sys.stdin:
        req = json.loads(line)
        if req["method"] == "start":
            assert "connection_env" not in req["config"]
            result = {
                "episode_timeout": 30, "trial_dir": "/tmp/trial",
                "command_timeout": 180, "verifier_timeout": 600, "diagnostic_timeout": 30,
            }
        elif req["method"] == "verify":
            result = 1.0
        elif req.get("command") == "sleep":
            time.sleep(60)
        elif req.get("command") == "connection":
            result = {"stdout": os.environ.get("E2B_API_URL"), "exit_code": 0}
        elif req.get("command") == "deadline":
            result = {"stdout": req["timeout_sec"], "exit_code": 0}
        elif req.get("command") == "fail":
            print(json.dumps({"error": "VerifierError"}), flush=True)
            continue
        else:
            result = {"stdout": req["command"], "exit_code": 0}
        print(json.dumps({"result": result}), flush=True)
finally:
    marker.touch()
""")
    return RemoteHarborSandbox(
        "task",
        "digest",
        python=sys.executable,
        repo_dir=str(tmp_path),
        api_key_file="unused",
        connection_env={"E2B_API_URL": "https://api.sandbox.sankuai.com"},
    ), tmp_path / "closed"


@pytest.mark.asyncio
async def test_subprocess_roundtrip_and_cleanup(sandbox):
    env, marker = sandbox
    await env.start()
    assert env.episode_timeout == 30
    assert env.command_timeout == 180 and env.verifier_timeout == 600 and env.diagnostic_timeout == 30
    command = "echo '$HOME'; printf '\\n'"
    assert (await env.execute(command))["stdout"] == command
    assert await env.verify() == 1.0
    await env.close()
    assert marker.exists() and env.process.returncode == 0


@pytest.mark.asyncio
async def test_command_deadline_is_forwarded_and_capped(sandbox):
    env, _ = sandbox
    await env.start()
    try:
        assert (await env.execute("deadline", timeout_sec=12.5))["stdout"] == 12.5
        assert (await env.execute("deadline", timeout_sec=999))["stdout"] == 180
    finally:
        await env.close()


@pytest.mark.asyncio
async def test_cancelled_rpc_terminates_worker_and_cleans_up(sandbox):
    env, marker = sandbox
    await env.start()
    task = asyncio.create_task(env.execute("sleep"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await env.close()
    assert marker.exists() and env.process.returncode == 0


@pytest.mark.asyncio
async def test_worker_errors_do_not_turn_into_zero_reward(sandbox):
    env, marker = sandbox
    await env.start()
    with pytest.raises(RuntimeError, match="VerifierError"):
        await env.execute("fail")
    await env.close()
    assert marker.exists()


@pytest.mark.asyncio
async def test_explicit_service_address_overrides_remote_host_environment(sandbox, monkeypatch):
    monkeypatch.setenv("E2B_API_URL", "https://wrong-host.invalid")
    env, marker = sandbox
    await env.start()
    assert (await env.execute("connection"))["stdout"] == "https://api.sandbox.sankuai.com"
    await env.close()
    assert marker.exists()


def test_shared_worker_accepts_old_snapshot_and_long_protocol_lines(tmp_path, monkeypatch):
    """The shared worker must remain callable by already-running Ray snapshots."""
    monkeypatch.delenv("E2B_API_KEY_FILE", raising=False)
    worker = Path(__file__).resolve().parents[3] / "benchmark/harbor_me2b/training_worker.py"
    harness = f"""
import runpy, sys
from pathlib import Path
from types import SimpleNamespace
class OlderSandbox:
    def __init__(self, **kwargs):
        self.episode_timeout = 600
        self.command_timeout = 60
        self.verifier_timeout = 120
        self.paths = SimpleNamespace(trial_dir=Path({str(tmp_path)!r}))
    async def start(self): pass
    async def execute(self, command): return {{'length': len(command)}}
    async def close(self): (self.paths.trial_dir / 'closed').touch()
sys.modules['examples.tmax.sandbox'] = SimpleNamespace(HarborSandbox=OlderSandbox)
runpy.run_path({str(worker)!r}, run_name='__main__')
"""
    command = "echo " + "\n" * 40000
    requests = [{"method": "start", "config": {}}, {"method": "execute", "command": command}]
    result = subprocess.run(
        [sys.executable, "-c", harness],
        input="".join(json.dumps(request) + "\n" for request in requests),
        text=True,
        capture_output=True,
        timeout=10,
        check=True,
    )
    responses = [json.loads(line)["result"] for line in result.stdout.splitlines()]
    assert responses[0]["verifier_timeout"] == 120
    assert responses[0]["diagnostic_timeout"] == 30
    assert responses[1] == {"length": len(command)}
    assert (tmp_path / "closed").exists()
