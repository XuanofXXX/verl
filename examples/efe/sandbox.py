"""Adapted EFE harness: trusted frozen state, separate verifier, no agent code replay.

The original RCB monitor/Compose stack is not reproduced. Scores are smoke/training
rewards, not official EFE evaluation results. Both sandboxes have egress disabled.
"""

import asyncio
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from me2b import AsyncSandbox, CommandExitException

from examples.efe.tasks import inspect_task
from examples.tmax.tasks import parse_reward

RUNTIME_ENV = {
    "PYTHONPATH": "/opt/tools",
    "MUJOCO_GL": "osmesa",
    "PYOPENGL_PLATFORM": "osmesa",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
}


class EFESandbox:
    def __init__(
        self,
        task_dir,
        task_sha256,
        source_dir,
        template,
        expected_template,
        log_dir,
        setup_timeout=180,
        episode_timeout=1800,
        command_timeout=180,
        verifier_timeout=600,
        cleanup_timeout=120,
        output_chars=12000,
        backend="me2b",
    ):
        if backend != "me2b" or template != expected_template:
            raise ValueError("EFE requires the template pinned in the dataset")
        _, digest, self.assets = inspect_task(task_dir, source_dir)
        if digest != task_sha256:
            raise ValueError("EFE task/tooling hash changed after data preparation")
        if max(setup_timeout, episode_timeout, command_timeout, verifier_timeout, cleanup_timeout) > 3000:
            raise ValueError("Timeout exceeds the single-lease smoke harness limit")
        if min(setup_timeout, episode_timeout, command_timeout, verifier_timeout, cleanup_timeout, output_chars) <= 0:
            raise ValueError("Timeouts and output limits must be positive")
        if setup_timeout + episode_timeout + verifier_timeout > 3300:
            raise ValueError("Combined episode deadlines must leave cleanup time within the 3600-second lease")
        self.template = template
        self.setup_timeout, self.episode_timeout = setup_timeout, episode_timeout
        self.command_timeout, self.verifier_timeout = command_timeout, verifier_timeout
        self.cleanup_timeout, self.output_chars = cleanup_timeout, int(output_chars)
        self.paths = SimpleNamespace(trial_dir=Path(log_dir).resolve() / uuid4().hex)
        self.paths.trial_dir.mkdir(parents=True)
        self.agent = self.verifier = None
        self.report = {"task_sha256": digest, "template": template, "official_environment": False}

    def save_report(self):
        (self.paths.trial_dir / "environment.json").write_text(json.dumps(self.report, indent=2))

    async def create(self, role):
        sandbox = await AsyncSandbox.create(
            template=self.template,
            timeout=3600,
            api_key=os.environ["E2B_API_KEY"],
            envs=RUNTIME_ENV,
            allow_internet_access=False,
            request_timeout=30,
            metadata={"efe_role": role, "efe_trial": self.paths.trial_dir.name},
        )
        setattr(self, role, sandbox)
        self.report[role + "_id"] = sandbox.sandbox_id
        self.save_report()
        result = await self.command(sandbox, "mkdir -p /opt/tools /app/output /tests /logs/verifier", 30)
        if result["exit_code"]:
            raise RuntimeError(f"Failed to initialize {role}: {result}")
        await sandbox.files.write("/opt/tools/mw_tool.py", self.assets["mw_tool"].read_bytes(), user="root")
        target = "/app/instance.npz" if role == "agent" else "/tests/instance.npz"
        asset = "instance" if role == "agent" else "verifier_instance"
        await sandbox.files.write(target, self.assets[asset].read_bytes(), user="root")
        return sandbox

    async def start(self):
        async with asyncio.timeout(self.setup_timeout):
            await self.create("agent")
            result = await self.command(
                self.agent,
                "python - <<'PY'\n"
                "import json, sys, importlib.util, mujoco, numpy, gymnasium, mw_tool\n"
                "assert mujoco.__version__ == '3.3.0'\n"
                "assert importlib.util.find_spec('metaworld.policies') is None\n"
                "s=mw_tool.Session(); h=s.state_sha(); s.step([0,0,0,0]); s.reset()\n"
                "assert s.state_sha() == h\n"
                "print(json.dumps(dict(python=sys.version, mujoco=mujoco.__version__, "
                "numpy=numpy.__version__, gymnasium=gymnasium.__version__, "
                "initial_state_sha=h, instance_sha=s.instance_sha, reset_exact=True)))\n"
                "s.close()\nPY",
                90,
            )
            (self.paths.trial_dir / "startup.json").write_text(json.dumps(result, indent=2))
            if result["exit_code"]:
                raise RuntimeError(f"EFE environment probe failed: {result}")

    async def command(self, sandbox, command, timeout):
        try:
            result = await sandbox.commands.run(
                command,
                user="root",
                cwd="/app",
                envs=RUNTIME_ENV,
                timeout=timeout,
                request_timeout=30,
            )
        except CommandExitException as exc:
            result = exc
        return {"exit_code": result.exit_code, "stdout": result.stdout, "stderr": result.stderr}

    async def execute(self, command, timeout_sec=None):
        timeout = min(self.command_timeout, timeout_sec) if timeout_sec is not None else self.command_timeout
        result = await self.command(self.agent, command, timeout)
        with (self.paths.trial_dir / "commands.jsonl").open("a") as log:
            log.write(json.dumps({"time": time.time(), "command": command, **result}) + "\n")
        for key in ("stdout", "stderr"):
            result[key + "_truncated"] = len(result[key]) > self.output_chars
            result[key] = result[key][: self.output_chars]
        return result

    async def verify(self):
        # Freeze the submitted bytes before starting a distinct trusted verifier.
        async with asyncio.timeout(self.verifier_timeout):
            trajectory = None
            path = "/app/output/trajectory.npz"
            if await self.agent.files.exists(path, user="root"):
                info = await self.agent.files.get_info(path, user="root")
                if info.size > 2_000_000 or info.symlink_target:
                    trajectory = b"invalid oversized or symlink trajectory"
                else:
                    trajectory = bytes(await self.agent.files.read(path, format="bytes", user="root"))
                (self.paths.trial_dir / "trajectory.npz").write_bytes(trajectory)
            await self.create("verifier")
            if trajectory is not None:
                await self.verifier.files.write(path, trajectory, user="root")
            await self.verifier.files.write("/tests/grade.py", self.assets["grade"].read_bytes(), user="root")
            result = await self.command(self.verifier, "python /tests/grade.py", self.verifier_timeout)
            (self.paths.trial_dir / "verifier_process.json").write_text(json.dumps(result, indent=2))
            if result["exit_code"]:
                raise RuntimeError(f"EFE verifier process failed: {result}")
            for name in (
                "reward.json",
                "reward.txt",
                "replay-0.json",
                "replay-0.log",
                "grader_error.txt",
                "invalid_trajectory.txt",
                "replay.mp4",
                "replay.last.png",
            ):
                remote = "/logs/verifier/" + name
                if await self.verifier.files.exists(remote, user="root"):
                    data = await self.verifier.files.read(remote, format="bytes", user="root")
                    (self.paths.trial_dir / name).write_bytes(data)
            reward = json.loads((self.paths.trial_dir / "reward.json").read_text())
            if reward.get("grader_error") != 0:
                raise RuntimeError("EFE grader failed; inspect grader_error.txt (not a zero-reward sample)")
            return parse_reward(reward, key="success")

    async def close(self):
        errors = []
        for role in ("agent", "verifier"):
            sandbox = getattr(self, role)
            if sandbox is not None:
                try:
                    async with asyncio.timeout(self.cleanup_timeout / 2):
                        await sandbox.kill(request_timeout=30)
                    setattr(self, role, None)
                    self.report[role + "_deleted"] = True
                except Exception as exc:
                    errors.append(exc)
        self.save_report()
        if errors:
            raise RuntimeError("EFE sandbox cleanup failed; IDs are in environment.json") from errors[0]
