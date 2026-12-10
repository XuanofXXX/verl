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
"""Validate and fingerprint local Harbor tasks without importing a sandbox SDK."""

import hashlib
import json
import math
import re
import shlex
from functools import cache
from pathlib import Path

import tomllib

SYSTEM_PROMPT = """Solve the task by interacting with its Linux terminal.
Call bash with a command to inspect files, edit files, and run programs. Files and
services persist across calls, but each command starts a fresh shell: use explicit
paths or cd in each command. Only one bash call is allowed per turn. When finished,
give a final response without a tool call. Your final environment state is tested.
"""

BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Run a shell command synchronously by default. For a long-running service, use mode=start "
            "with a foreground command (omit &). It returns a task_id. Use status, logs (latest output), "
            "or stop with that task_id. Services persist through verification unless stopped."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "mode": {"type": "string", "enum": ["run", "start", "status", "logs", "stop"]},
                "task_id": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
}


def discover_tasks(tasks_root):
    """Prefer the flat Harbor export layout; don't walk thousands of fixture trees."""
    root = Path(tasks_root).resolve()
    if (root / "task.toml").is_file():
        return [root]
    configs = list(root.glob("*/task.toml"))
    if not configs:
        configs = list(root.rglob("task.toml"))
    return sorted(p.parent for p in configs if not any(part.startswith(".") for part in p.relative_to(root).parts))


def task_digest(task_dir):
    root = Path(task_dir).resolve()
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Task assets must not contain symlinks: {path}")
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            with path.open("rb") as stream:
                digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def inspect_task(task_dir):
    root = Path(task_dir).resolve()
    for name in ("instruction.md", "task.toml", "tests/test.sh"):
        if not (root / name).is_file():
            raise ValueError(f"Missing Harbor task asset: {root / name}")
    config = tomllib.loads((root / "task.toml").read_text())
    environment, verifier = config.get("environment", {}), config.get("verifier", {})
    if config.get("steps") or environment.get("os", "linux") != "linux":
        raise ValueError("This adapter supports single-stage Linux Harbor tasks")
    if verifier.get("environment_mode", "shared") != "shared" or verifier.get("collect"):
        raise ValueError("Separate verifiers and verifier.collect require a dedicated adapter")
    if any(config.get(phase, {}).get("network_mode") is not None for phase in ("agent", "verifier")):
        raise ValueError("Use environment-level network policy; phase-specific network switching is not supported")
    if not environment.get("docker_image") and not (root / "environment").is_dir():
        raise ValueError(f"Missing environment for {root}")
    instruction = (root / "instruction.md").read_text()
    if not instruction.strip():
        raise ValueError(f"Empty instruction: {root}")
    return instruction, task_digest(root)


def parse_reward(rewards, key="reward"):
    if not isinstance(rewards, dict) or key not in rewards:
        raise ValueError(f"Verifier did not produce reward key {key!r}: {rewards!r}")
    value = rewards[key]
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("Verifier reward must be numeric")
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Verifier reward outside [0, 1]: {value}")
    return float(value)


@cache
def _background_script():
    return Path(__file__).with_name("background.sh").read_text()


def parse_command(arguments):
    args = json.loads(arguments)
    if not isinstance(args, dict):
        raise ValueError("Expected a bash argument object")
    mode = args.get("mode", "run")
    if mode in ("run", "start"):
        if set(args) - {"mode", "command"}:
            raise ValueError("Use command with run or start")
        value = args.get("command")
        if not isinstance(value, str) or not value.strip() or len(value) > 65536:
            raise ValueError("command must be a nonempty string of at most 65536 characters")
        if mode == "run":
            return value
    elif mode in ("status", "logs", "stop"):
        value = args.get("task_id")
        if set(args) != {"mode", "task_id"} or not isinstance(value, str) or not re.fullmatch(
            r"tmax-bg-[a-zA-Z0-9]{12}", value
        ):
            raise ValueError("Provide the task_id returned by start")
    else:
        raise ValueError("Unknown bash mode")
    return shlex.join(["bash", "-c", _background_script(), "tmax", mode, value])
