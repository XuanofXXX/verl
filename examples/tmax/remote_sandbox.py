"""Async JSON-lines bridge to the pinned Harbor interpreter (no Harbor imports here)."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace


class RemoteHarborSandbox:
    worker_module = "harbor_me2b.training_worker"

    def __init__(self, task_dir, task_sha256, python, repo_dir, api_key_file, connection_env=None, **sandbox):
        self.python, self.repo_dir = python, repo_dir
        self.request = dict(task_dir=task_dir, task_sha256=task_sha256, **sandbox)
        self.api_key_file = api_key_file
        self.connection_env = connection_env or {}
        if set(self.connection_env) - {"E2B_DOMAIN", "E2B_API_URL"}:
            raise ValueError("Only the sandbox service domain and API URL belong in connection_env")
        self.process = None
        self.broken = False
        self.cleanup_timeout = float(sandbox.get("cleanup_timeout", 120))
        self.command_timeout = float(sandbox.get("command_timeout", 60))
        self.verifier_timeout = sandbox.get("verifier_timeout_override") or sandbox.get("verifier_timeout", 600)
        self.diagnostic_timeout = float(sandbox.get("diagnostic_timeout", 30))

    async def _call(self, method, **params):
        try:
            self.process.stdin.write((json.dumps(dict(method=method, **params)) + "\n").encode())
            await self.process.stdin.drain()
            line = await self.process.stdout.readline()
            if not line:
                raise RuntimeError("Harbor subprocess exited; inspect the worker stderr")
            response = json.loads(line)
            if "error" in response:
                error = TimeoutError if method == "verify" and response["error"] == "TimeoutError" else RuntimeError
                raise error(
                    f"Harbor {method} failed: {response['error']}; trial_dir={response.get('trial_dir')}"
                )
            return response["result"]
        except BaseException:
            self.broken = True
            raise

    async def start(self):
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([self.repo_dir, str(Path(self.repo_dir) / "benchmark")])
        env["E2B_API_KEY_FILE"] = self.api_key_file
        env.update(self.connection_env)
        # The training template resets no_proxy. Restore internal routing in this child only.
        for key in ("no_proxy", "NO_PROXY"):
            env[key] = env.get(key, "") + ",localhost,127.0.0.1,.sankuai.com"
        self.process = await asyncio.create_subprocess_exec(
            self.python,
            "-m",
            self.worker_module,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            env=env,
            limit=1024 * 1024,
        )
        pool_wait = self.request.get("template_pool", {}).get("wait_timeout", 0)
        async with asyncio.timeout(float(self.request.get("setup_timeout", 900)) + pool_wait + 30):
            result = await self._call("start", config=self.request)
        self.episode_timeout = result["episode_timeout"]
        self.command_timeout = result.get("command_timeout", self.command_timeout)
        self.verifier_timeout = float(result.get("verifier_timeout", self.verifier_timeout))
        self.diagnostic_timeout = result.get("diagnostic_timeout", self.diagnostic_timeout)
        self.paths = SimpleNamespace(trial_dir=Path(result["trial_dir"]))

    async def execute(self, command, timeout_sec=None):
        timeout = min(self.command_timeout, timeout_sec) if timeout_sec is not None else self.command_timeout
        async with asyncio.timeout(timeout + 60):
            return await self._call("execute", command=command, timeout_sec=timeout)

    async def verify(self):
        async with asyncio.timeout(self.verifier_timeout + self.diagnostic_timeout + 30):
            return await self._call("verify")

    async def close(self):
        if self.process is None:
            return
        try:
            if self.process.returncode is None:
                if self.broken:
                    # SIGTERM cancels the worker coroutine, which deletes its sandbox in finally.
                    self.process.terminate()
                else:
                    self.process.stdin.close()
                await asyncio.wait_for(self.process.wait(), self.cleanup_timeout + 10)
            if self.process.returncode:
                raise RuntimeError(f"Harbor worker exited with status {self.process.returncode}")
        except BaseException:
            if self.process.returncode is None:
                self.process.kill()
                await self.process.wait()
            raise
