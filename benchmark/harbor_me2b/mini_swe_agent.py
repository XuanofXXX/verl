"""External Harbor adapter: mini runs on the host, actions run in the sandbox."""

import asyncio
import contextlib
import importlib.metadata
import json
import os
import socket
import sys
from importlib.resources import files

import yaml
from harbor.agents.base import BaseAgent
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.mini_swe_agent import MiniSweAgent as InstalledMiniSweAgent
from harbor.models.agent.context import ModelUsage


class HostMiniSweAgent(BaseAgent):
    capabilities = AgentCapabilities(atif=True)

    def __init__(
        self,
        *args,
        api_base="http://127.0.0.1:18080/v1",
        mode="text",
        step_limit=200,
        command_timeout=120,
        model_timeout=180,
        max_tokens=4096,
        temperature=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if mode not in {"text", "tool"}:
            raise ValueError("mode must be text or tool")
        if min(step_limit, command_timeout, model_timeout, max_tokens) <= 0:
            raise ValueError("step/token limits and timeouts must be positive")
        if not self.model_name:
            raise ValueError("model_name is required")
        filename = "mini_textbased.yaml" if mode == "text" else "mini.yaml"
        self.config = yaml.safe_load(files("minisweagent.config").joinpath(filename).read_text())
        self.config["agent"].update(step_limit=step_limit, cost_limit=0)
        self.config["environment"].update(timeout=command_timeout)
        self.config["model"].update(
            model_name=self.model_name,
            model_class="litellm_textbased" if mode == "text" else "litellm",
            cost_tracking="ignore_errors",
        )
        self.config["model"].setdefault("model_kwargs", {}).update(
            api_base=api_base,
            timeout=model_timeout,
            max_tokens=max_tokens,
            temperature=temperature,
            num_retries=0,
        )
        self._template_vars = {}

    @staticmethod
    def name():
        return "mini-swe-agent-host"

    def version(self):
        return importlib.metadata.version("mini-swe-agent")

    async def setup(self, environment):
        # Respect Harbor's configured default user and task working directory.
        result = await environment.exec("uname -s; uname -r; uname -v; uname -m", timeout_sec=30)
        if result.return_code:
            raise RuntimeError(f"Cannot inspect sandbox platform: {result.stderr}")
        values = result.stdout.splitlines()
        if len(values) != 4:
            raise RuntimeError("Unexpected sandbox uname output")
        self._template_vars = dict(zip(("system", "release", "version", "machine"), values, strict=True))

    def populate_context_post_run(self, context):
        # Harbor's pinned converter handles the native mini trajectory and usage.
        InstalledMiniSweAgent.populate_context_post_run(self, context)
        if context.n_input_tokens is not None:
            context.model_usage = {
                self.model_name: ModelUsage(
                    n_input_tokens=context.n_input_tokens,
                    n_output_tokens=context.n_output_tokens or 0,
                    n_cache_tokens=context.n_cache_tokens or 0,
                    cost_usd=context.cost_usd,
                )
            }

    async def run(self, instruction, environment, context):
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.config["agent"]["output_path"] = str((self.logs_dir / "mini-swe-agent.trajectory.json").resolve())
        parent, child = socket.socketpair()
        process = None
        writer = None
        # No credentials in config/trajectory: LiteLLM reads the inherited env.
        worker_env = (
            os.environ | self._extra_env | {"MSWEA_SILENT_STARTUP": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
        )
        worker_env.setdefault("OPENAI_API_KEY", "local-vllm")
        # HTTP clients differ in which casing they honor. Preserve both sets of
        # existing bypass rules and always keep local model requests local.
        bypass = dict.fromkeys(
            entry.strip()
            for value in (worker_env.get("no_proxy", ""), worker_env.get("NO_PROXY", ""), "localhost,127.0.0.1,::1")
            for entry in value.split(",")
            if entry.strip()
        )
        worker_env["no_proxy"] = worker_env["NO_PROXY"] = ",".join(bypass)
        try:
            with (self.logs_dir / "mini-worker.log").open("wb") as log:
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-m",
                    "harbor_me2b.mini_worker",
                    str(child.fileno()),
                    pass_fds=(child.fileno(),),
                    stdout=log,
                    stderr=log,
                    env=worker_env,
                )
                child.close()
                reader, writer = await asyncio.open_connection(sock=parent, limit=16 * 1024 * 1024)
                writer.write(
                    (
                        json.dumps(
                            {"config": self.config, "instruction": instruction, "template_vars": self._template_vars}
                        )
                        + "\n"
                    ).encode()
                )
                await writer.drain()
                finished = False
                while line := await reader.readline():
                    request = json.loads(line)
                    self.populate_context_post_run(context)
                    if request["type"] == "finished":
                        context.metadata = (context.metadata or {}) | {
                            "mini_exit_status": request["result"].get("exit_status")
                        }
                        finished = True
                        break
                    if request["type"] != "execute":
                        raise RuntimeError("Unknown mini worker request")
                    try:
                        result = await environment.exec(
                            request["command"],
                            cwd=request["cwd"],
                            env=request["env"],
                            timeout_sec=request["timeout"],
                        )
                        response = {
                            "output": (result.stdout or "") + (result.stderr or ""),
                            "returncode": result.return_code,
                            "exception_info": "",
                        }
                    except TimeoutError:
                        response = {
                            "output": "",
                            "returncode": -1,
                            "exception_info": f"Command timed out after {request['timeout']} seconds",
                            "extra": {"exception_type": "TimeoutError"},
                        }
                    # Transport/platform failures propagate, not disguised as task failures.
                    writer.write((json.dumps(response) + "\n").encode())
                    await writer.drain()
                code = await process.wait()
                if code or not finished:
                    raise RuntimeError(f"mini worker exited with code {code}; see mini-worker.log")
        finally:
            # Cancellation also propagates to the in-flight environment.exec, which
            # kills the remote command. Kill/reap the model client before returning.
            if process is not None and process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.kill()
                await process.wait()
            if writer is not None:
                writer.close()
                with contextlib.suppress(ConnectionError):
                    await writer.wait_closed()
            parent.close()
            child.close()
            self.populate_context_post_run(context)
