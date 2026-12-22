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
"""One official Harbor Docker environment per rollout; never execute actions on the host."""

import asyncio
import json
import logging
import math
import time
from pathlib import Path
from uuid import uuid4

from examples.tmax.tasks import inspect_task, parse_reward

logger = logging.getLogger(__name__)


class HarborSandbox:
    def __init__(
        self,
        task_dir,
        task_sha256,
        log_dir,
        command_timeout=60,
        output_chars=8192,
        setup_timeout=900,
        verifier_timeout=600,
        cleanup_timeout=120,
        backend="docker",
        template_map=None,
        allow_adapted_environment=False,
        persistent_env=None,
        expected_template=None,
        episode_timeout=None,
        verifier_timeout_override=None,
        diagnostic_timeout=30,
        disk_tmpdir=False,
    ):
        # Optional dependency: installing this example must not change verl's core dependencies.
        from harbor.environments.factory import EnvironmentFactory
        from harbor.models.environment_type import EnvironmentType
        from harbor.models.task.task import Task
        from harbor.models.trial.paths import TrialPaths

        _, digest = inspect_task(task_dir)
        if digest != task_sha256:
            raise ValueError("Task assets changed after preprocessing; rebuild the parquet and qualification report")
        self.task = Task(task_dir=Path(task_dir))
        self.episode_timeout = float(
            episode_timeout if episode_timeout is not None else (self.task.config.agent.timeout_sec or 1800)
        )
        self.command_timeout, self.output_chars = int(command_timeout), int(output_chars)
        self.setup_timeout = min(float(setup_timeout), self.task.config.environment.build_timeout_sec)
        self.verifier_timeout = float(self.task.config.verifier.timeout_sec)
        if verifier_timeout is not None:
            self.verifier_timeout = min(float(verifier_timeout), self.verifier_timeout)
        if verifier_timeout_override is not None:
            # Explicit training adaptation; leave the pinned task assets unchanged.
            self.verifier_timeout = float(verifier_timeout_override)
        self.cleanup_timeout = float(cleanup_timeout)
        self.diagnostic_timeout = float(diagnostic_timeout)
        limits = (
            self.command_timeout,
            self.output_chars,
            self.setup_timeout,
            self.verifier_timeout,
            self.cleanup_timeout,
            self.episode_timeout,
            self.diagnostic_timeout,
        )
        if any(not math.isfinite(value) or value <= 0 for value in limits):
            raise ValueError("Sandbox limits must be positive")
        self.paths = TrialPaths(trial_dir=Path(log_dir).resolve() / uuid4().hex)
        self.paths.mkdir()
        self.paths.chmod_dir()
        # Only trial-local logs are mounted. Neither checkout, task tests, solution,
        # Docker socket nor model credentials are passed into the agent container.
        mounts = [{"source": str(self.paths.verifier_dir), "target": "/logs/verifier", "type": "bind"}]
        environment_args = dict(
            environment_dir=self.task.paths.environment_dir,
            environment_name=self.task.paths.task_dir.name if backend == "me2b" else f"tmax-{digest[:16]}",
            session_id=self.paths.trial_dir.name,
            trial_paths=self.paths,
            task_env_config=self.task.config.environment,
            network_policy=self.task.config.environment.resolve_baseline(),
            persistent_env=persistent_env or {},
        )
        if backend == "me2b":
            from harbor_me2b.environment import Me2BEnvironment

            entries = json.loads(Path(template_map).read_text())
            entry = entries.get(Path(task_dir).name, {})
            if entry.get("task_sha256") != digest:
                raise ValueError("ME2B template does not match the current task assets")
            if expected_template is not None and entry.get("template") != expected_template:
                raise ValueError("ME2B template changed after qualification; requalify and prepare the data")
            self.environment = Me2BEnvironment(
                **environment_args,
                template_map=template_map,
                disk_tmpdir=disk_tmpdir,
                allow_adapted_environment=allow_adapted_environment,
            )
        elif backend == "docker":
            self.environment = EnvironmentFactory.create_environment(
                **environment_args,
                type=EnvironmentType.DOCKER,
                mounts=mounts,
                override_cpus=self.task.config.environment.cpus or 2,
                override_memory_mb=self.task.config.environment.memory_mb or 4096,
                override_gpus=0,
            )
        else:
            raise ValueError(f"Unknown sandbox backend: {backend}")
        self.environment.ddefault_user = self.task.config.agent.user
        (self.paths.trial_dir / "task.json").write_text(
            json.dumps(
                {
                    "task_dir": str(Path(task_dir).resolve()),
                    "task_sha256": digest,
                    **({"template": entry["template"], "build_id": entry.get("build_id")} if backend == "me2b" else {}),
                    "episode_timeout": self.episode_timeout,
                    "command_timeout": self.command_timeout,
                    "verifier_timeout": self.verifier_timeout,
                    "task_verifier_timeout": self.task.config.verifier.timeout_sec,
                }
            )
        )

    async def start(self):
        async with asyncio.timeout(self.setup_timeout):
            await self.environment.start(force_build=False)
            await self.environment.run_healthcheck()
            result = await self.environment.exec(
                "command -v bash && test ! -e /tests/test.sh && test ! -e /solution/solve.sh",
                timeout_sec=30,
            )
            if result.return_code:
                raise RuntimeError("Sandbox requires bash and must not expose tests or the oracle")

    async def execute(self, command, timeout_sec=None):
        if timeout_sec is not None and (not math.isfinite(timeout_sec) or timeout_sec <= 0):
            raise ValueError("Command timeout must be finite and positive")
        timeout = min(self.command_timeout, timeout_sec) if timeout_sec is not None else self.command_timeout
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Command timeout must be finite and positive")
        started = time.monotonic()
        audit = {"command": command, "timeout_sec": timeout}
        try:
            # The environment owns execution and timeout cleanup. Only format
            # the result here; nonzero exits are ordinary tool observations.
            try:
                result = await self.environment.exec(command, timeout_sec=timeout)
            except TimeoutError:
                observation = {
                    "exit_code": 124,
                    "timed_out": True,
                    "stdout": "",
                    "stderr": f"Command exceeded its {timeout:g}s time limit; environment cleanup was requested.",
                }
            else:
                observation = {
                    "exit_code": result.return_code,
                    "timed_out": False,
                    "stdout": result.stdout or "",
                    "stderr": result.stderr or "",
                }
            for name in ("stdout", "stderr"):
                output = observation[name]
                observation[name] = output[: self.output_chars]
                observation[f"{name}_truncated"] = len(output) > self.output_chars
            observation["output_limit_chars"] = self.output_chars
            observation["timeout_sec"] = timeout
            audit.update(observation)
        except BaseException as exc:
            audit["error"] = type(exc).__name__
            raise
        finally:
            audit["elapsed_sec"] = time.monotonic() - started
            with (self.paths.trial_dir / "commands.jsonl").open("a") as log:
                log.write(json.dumps(audit, ensure_ascii=False) + "\n")
        return observation

    async def _save_verifier_diagnostics(self):
        if self.environment.capabilities.mounted:
            return
        # Harbor normally downloads logs only after the verifier returns. Fetch
        # them before deleting an interrupted sandbox, without trusting a reward
        # from an incomplete verification or masking the original exception.
        async with asyncio.timeout(self.diagnostic_timeout):
            for name in ("test-stdout.txt", "test-stderr.txt", "reward.txt", "reward.json"):
                try:
                    await self.environment.download_file(f"/logs/verifier/{name}", self.paths.verifier_dir / name)
                except Exception:
                    logger.warning("Could not recover %s for trial %s", name, self.paths.trial_dir, exc_info=True)

    async def verify(self):
        from harbor.verifier.verifier import Verifier

        started = time.monotonic()
        status = {"timeout_sec": self.verifier_timeout, "stage": "prepare"}
        try:
            async with asyncio.timeout(self.verifier_timeout):
                # Discard agent-written reward files; only a fresh verifier result counts.
                for path in (self.paths.reward_text_path, self.paths.reward_json_path):
                    path.unlink(missing_ok=True)
                result = await self.environment.exec(
                    "rm -rf /tests && mkdir -p /logs/verifier && "
                    "rm -f /logs/verifier/reward.txt /logs/verifier/reward.json",
                    user="root",
                    timeout_sec=30,
                )
                if result.return_code:
                    raise RuntimeError("Failed to reset verifier inputs")
                status["stage"] = "verify"
                with self.environment.with_default_user(self.task.config.verifier.user):
                    result = await Verifier(
                        task=self.task,
                        trial_paths=self.paths,
                        environment=self.environment,
                    ).verify()
                score = parse_reward(result.rewards)
                status.update(stage="completed", reward=score)
        except BaseException as exc:
            status["error"] = type(exc).__name__
            try:
                await self._save_verifier_diagnostics()
            except Exception as diagnostic_error:
                status["diagnostic_error"] = type(diagnostic_error).__name__
                logger.warning("Verifier log recovery failed for %s", self.paths.trial_dir, exc_info=True)
            raise
        finally:
            status["elapsed_sec"] = time.monotonic() - started
            (self.paths.trial_dir / "verifier_status.json").write_text(json.dumps(status))
        (self.paths.trial_dir / "score.json").write_text(json.dumps({"reward": score}))
        return score

    async def close(self):
        await asyncio.wait_for(self.environment.stop(delete=True), timeout=self.cleanup_timeout)
