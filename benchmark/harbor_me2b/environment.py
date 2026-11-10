"""Run Harbor tasks in explicitly provisioned company sandbox templates."""

import asyncio
import contextlib
import json
import os
import re
import shlex
import tarfile
import tempfile
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import httpcore
import httpx
from harbor.environments.base import BaseEnvironment, ExecResult, transfer_tar_filter
from harbor.environments.capabilities import EnvironmentCapabilities, EnvironmentResourceCapabilities
from harbor.environments.definition import effective_exec_cwd, parse_dockerfile_workdir
from harbor.models.task.config import NetworkMode
from me2b import AsyncSandbox, CommandExitException


class Me2BEnvironment(BaseEnvironment):
    """Templates must already contain the task's image and startup services.

    CPU, memory and disk are properties of the selected company template, not
    per-instance create arguments. This backend does not claim to enforce them.
    """

    def __init__(
        self,
        *args,
        template: str | None = None,
        template_map: str | None = None,
        sandbox_timeout: int = 3600,
        template_user: str = "root",
        allow_adapted_environment: bool = False,
        ensure_tmux: bool = False,
        network_probe_urls: list[str] | None = None,
        disk_tmpdir: bool = False,
        **kwargs,
    ):
        if bool(template) == bool(template_map):
            raise ValueError("Specify exactly one of template or template_map")
        if sandbox_timeout <= 0:
            raise ValueError("sandbox_timeout must be positive")
        self.ensure_tmux = ensure_tmux
        self.network_probe_urls = network_probe_urls or []
        for url in self.network_probe_urls:
            parsed = urlsplit(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("Network probes require HTTPS URLs without credentials")
        self.disk_tmpdir = disk_tmpdir
        self._logs_ready = False
        self._collecting_logs = False
        self.template = template
        # The company endpoint rejects a single lease longer than one hour.
        # Renew the lease while Harbor is using the instance.
        self.sandbox_timeout = min(sandbox_timeout, 3600)
        self.template_user = template_user
        self._sandbox = None
        self._lease_task = None
        super().__init__(*args, **kwargs)
        if template_map:
            entries = json.loads(Path(template_map).read_text())
            entry = entries.get(self.environment_name, {})
            if not entry.get("template"):
                raise ValueError(f"No prepared template for task {self.environment_name}")
            if entry.get("docker_image") != self.task_env_config.docker_image:
                raise ValueError(f"Template image mismatch for task {self.environment_name}")
            if entry.get("official_environment") is False and not allow_adapted_environment:
                raise ValueError(f"Modified base environment is not allowed for task {self.environment_name}")
            self.template = entry["template"]
            self.template_user = entry.get("user", template_user)
        dockerfile = self.environment_dir / "Dockerfile"
        self._workdir = parse_dockerfile_workdir(dockerfile) if dockerfile.exists() else None

    @staticmethod
    def type() -> str:
        return "me2b"

    @classmethod
    def preflight(cls):
        if not os.environ.get("E2B_API_KEY"):
            raise ValueError("Set E2B_API_KEY for the company sandbox platform")

    @classmethod
    def resource_capabilities(cls):
        return EnvironmentResourceCapabilities()

    @property
    def capabilities(self):
        return EnvironmentCapabilities(disable_internet=True)

    def _validate_definition(self):
        if any(self.environment_dir.glob("*compose*.y*ml")):
            raise ValueError("me2b does not support Compose task environments")

    def _require_sandbox(self):
        if self._sandbox is None:
            raise RuntimeError("Sandbox has not been started")
        return self._sandbox

    async def start(self, force_build: bool):
        if force_build:
            raise ValueError("Build the company template first; force_build is unsupported")
        if self._sandbox is not None:
            raise RuntimeError("Sandbox already started")
        self.preflight()
        self.logger.warning(
            "Using prebuilt me2b template %s; verify its image, CPU, memory, disk and USER "
            "against task.toml. Harbor resource values are not applied at creation.",
            self.template,
        )
        self._sandbox = await AsyncSandbox.create(
            template=self.template,
            timeout=self.sandbox_timeout,
            api_key=os.environ["E2B_API_KEY"],
            envs=self._startup_env(),
            metadata={"harbor_session": self.session_id},
            allow_internet_access=self.network_policy.network_mode != NetworkMode.NO_NETWORK,
            request_timeout=30,
        )
        self.logger.info("Created company sandbox %s", self._sandbox.sandbox_id)
        self._lease_task = asyncio.create_task(self._renew_lease())
        # Harbor recovers logs/artifacts after a preparation error or cancellation
        # and calls stop() in Trial._finalize(). Keep the instance alive until
        # then; destroying it here causes secondary errors during recovery.
        # Direct callers must also call stop() in finally, even if start fails.
        workdir = effective_exec_cwd(None, self.task_env_config.workdir, self._workdir)
        if workdir:
            await self._checked(f"mkdir -p -- {shlex.quote(workdir)}")
        await self.ensure_dirs(self._mount_targets(writable_only=True))
        await self._upload_environment_dir_after_start()
        self._logs_ready = True
        await self._prepare_runtime()

    def _save_diagnostic(self, name: str, text: str):
        path = self.trial_paths.trial_dir / "infrastructure"
        path.mkdir(parents=True, exist_ok=True)
        (path / name).write_text(text)

    async def _prepare_runtime(self):
        # This is harness setup, outside the agent's task execution budget.
        probe = await self.exec("df -h / /tmp; df -i / /tmp; command -v tmux || true", user="root", timeout_sec=30)
        self._save_diagnostic("resources.txt", probe.stdout + probe.stderr)
        if self.disk_tmpdir:
            # Avoid the platform's small /tmp tmpfs without changing the task's
            # storage allocation. Keep the directory outside task artifacts.
            await self._checked("mkdir -p /var/tmp/harbor-tmp && chmod 1777 /var/tmp/harbor-tmp")
        online_probes = self.network_probe_urls if self.network_policy.network_mode != NetworkMode.NO_NETWORK else []
        if self.ensure_tmux or online_probes:
            tools = (["tmux"] if self.ensure_tmux else []) + (["curl"] if online_probes else [])
            tool_list = " ".join(tools)
            check = " && ".join(f"command -v {tool} >/dev/null 2>&1" for tool in tools)
            verify = " && ".join(f"{tool} --version" if tool == "curl" else "tmux -V" for tool in tools)
            command = (
                f"set -eu; if ! ( {check} ); then "
                "command -v apt-get >/dev/null || { "
                "echo 'Preinstall required harness tools in this template' >&2; exit 1; }; "
                "apt-get -o Acquire::Retries=2 -o Acquire::http::Timeout=20 "
                "-o Acquire::https::Timeout=20 update; "
                "DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=2 "
                f"-o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20 install -y {tool_list}; "
                f"fi; {verify}"
            )
            result = await self.exec(command, user="root", timeout_sec=240)
            self._save_diagnostic("tmux-setup.txt", result.stdout + result.stderr)
            if result.return_code:
                raise RuntimeError(
                    "Environment preparation failed: required harness tools unavailable; "
                    "see infrastructure/tmux-setup.txt"
                )
        if self.network_policy.network_mode == NetworkMode.NO_NETWORK:
            return
        for index, url in enumerate(self.network_probe_urls):
            # Do not print proxy environment variables or curl verbose headers.
            result = await self.exec(
                "curl --head --silent --show-error --location --fail --retry 1 "
                "--connect-timeout 10 --max-time 30 --output /dev/null "
                "--write-out 'http_code=%{http_code} connect_code=%{http_connect}\\n' " + shlex.quote(url),
                user="root",
                timeout_sec=70,
            )
            self._save_diagnostic(f"network-{index}.txt", f"URL: {url}\n" + result.stdout + result.stderr)
            if result.return_code:
                raise RuntimeError(f"Network preflight failed for {url}; see infrastructure/network-{index}.txt")

    async def _collect_logs(self):
        if not self._logs_ready or self._collecting_logs:
            return
        self._collecting_logs = True
        try:
            # A separate diagnostic snapshot never overwrites Harbor's scored
            # verifier files or the locally generated trajectory.
            for name in ("verifier", "agent"):
                try:
                    async with asyncio.timeout(30):
                        await self.download_dir(
                            f"/logs/{name}", self.trial_paths.trial_dir / "infrastructure" / "recovered" / name
                        )
                except Exception as exc:
                    self.logger.warning("Could not recover %s logs: %s", name, exc)
        finally:
            self._collecting_logs = False

    async def _renew_lease(self):
        interval = self.sandbox_timeout / 3
        while True:
            await asyncio.sleep(interval)
            try:
                await self._require_sandbox().set_timeout(self.sandbox_timeout, request_timeout=30)
                interval = self.sandbox_timeout / 3
            except Exception:
                self.logger.exception("Sandbox lease renewal failed; will retry")
                interval = min(30, self.sandbox_timeout / 3)

    async def stop(self, delete: bool):
        if self._sandbox is not None:
            await self._collect_logs()
        # Company sandboxes are ephemeral, including when Harbor requests stop
        # without delete. Keep the handle if destruction fails so it is retryable.
        if self._lease_task is not None:
            self._lease_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._lease_task
            self._lease_task = None
        if self._sandbox is not None:
            sandbox = self._sandbox
            await sandbox.kill()
            self.logger.info("Destroyed company sandbox %s", sandbox.sandbox_id)
            self._sandbox = None

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        sandbox = self._require_sandbox()
        resolved_user = self._resolve_user(user)
        # Only this exact, side-effect-free health check may be replayed.
        retryable = re.fullmatch(r"tmux has-session -t [A-Za-z0-9_-]+", command) is not None
        attempts = 3 if retryable else 1
        transport_errors = (
            httpcore.NetworkError,
            httpcore.ProtocolError,
            httpcore.TimeoutException,
            httpx.TransportError,
        )
        async with asyncio.timeout(timeout_sec or (30 if retryable else None)):
            for attempt in range(attempts):
                handle = None
                try:
                    merged_env = self._merge_env(env) or {}
                    if self.disk_tmpdir:
                        merged_env.setdefault("TMPDIR", "/var/tmp/harbor-tmp")
                    handle = await sandbox.commands.run(
                        command,
                        background=True,
                        cwd=effective_exec_cwd(cwd, self.task_env_config.workdir, self._workdir),
                        envs=merged_env,
                        user=str(resolved_user) if resolved_user is not None else self.template_user,
                        timeout=0,
                        request_timeout=30,
                    )
                    result = await handle.wait()
                except CommandExitException as exc:
                    result = exc
                except BaseException as exc:
                    if handle is not None:
                        self._save_diagnostic(
                            f"interrupted-{uuid.uuid4().hex}.txt",
                            f"type={type(exc).__name__} pid={handle.pid}\n"
                            + str(getattr(handle, "stdout", ""))
                            + str(getattr(handle, "stderr", "")),
                        )
                        try:
                            await asyncio.wait_for(handle.kill(), timeout=10)
                        except Exception:
                            self.logger.exception("Failed to kill interrupted command %s", handle.pid)
                    if isinstance(exc, transport_errors) and attempt + 1 < attempts:
                        self.logger.warning("Retrying read-only tmux health check after %s", type(exc).__name__)
                        await asyncio.sleep(0.2 * (attempt + 1))
                        continue
                    raise
                return ExecResult(stdout=result.stdout, stderr=result.stderr, return_code=result.exit_code)

    async def upload_file(self, source_path: Path | str, target_path: str):
        sandbox = self._require_sandbox()
        source = Path(source_path)
        await sandbox.files.write(target_path, source.read_bytes(), user="root")
        await self._checked(f"chmod {source.stat().st_mode & 0o777:o} -- {shlex.quote(target_path)}")

    async def download_file(self, source_path: str, target_path: Path | str):
        data = await self._require_sandbox().files.read(source_path, format="bytes", user="root")
        target = Path(target_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bytes(data))

    async def _checked(self, command: str):
        result = await self.exec(command, cwd="/", user="root", timeout_sec=600)
        if result.return_code:
            raise RuntimeError(f"File transfer command failed ({result.return_code}): {result.stderr}")

    async def upload_dir(self, source_dir: Path | str, target_dir: str):
        source = Path(source_dir)
        if not source.is_dir():
            raise NotADirectoryError(source)
        remote = f"/var/tmp/harbor-upload-{uuid.uuid4().hex}.tar.gz"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "files.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    tar.add(source, arcname=".")
                await self.upload_file(archive, remote)
            dest = shlex.quote(target_dir)
            await self._checked(f"mkdir -p -- {dest} && tar -xzf {remote} -C {dest} --no-same-owner")
        finally:
            try:
                await self.exec(f"rm -f -- {remote}", cwd="/", user="root", timeout_sec=5)
            except Exception:
                self.logger.warning("Could not remove transfer archive %s", remote)

    async def download_dir(self, source_dir: str, target_dir: Path | str):
        remote = f"/var/tmp/harbor-download-{uuid.uuid4().hex}.tar.gz"
        try:
            result = await self.exec(
                f"LC_ALL=C tar -czf {remote} -C {shlex.quote(source_dir)} .", cwd="/", user="root", timeout_sec=25
            )
            warnings = [line for line in result.stderr.splitlines() if line.strip()]
            changed_only = (
                result.return_code == 1
                and warnings
                and all(line.startswith("tar: ") and line.endswith(": file changed as we read it") for line in warnings)
            )
            if result.return_code and not changed_only:
                raise RuntimeError(f"Log archive failed ({result.return_code}): {result.stderr}")
            if changed_only:
                self.logger.warning("Saving partial snapshot of changing logs from %s", source_dir)
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "files.tar.gz"
                await self.download_file(remote, archive)
                target = Path(target_dir)
                target.mkdir(parents=True, exist_ok=True)
                with tarfile.open(archive, "r:gz") as tar:
                    tar.extractall(target, filter=transfer_tar_filter)
        finally:
            try:
                await self.exec(f"rm -f -- {remote}", cwd="/", user="root", timeout_sec=5)
            except Exception:
                self.logger.warning("Could not remove transfer archive %s", remote)
