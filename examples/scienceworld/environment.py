# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Async client for AgentGym's ScienceWorld CPU environment service."""

import math
from urllib.parse import urlsplit

SYSTEM_PROMPT = (
    "You are solving a task in ScienceWorld. Read the task and observations and execute one action at a time. "
    "Reply with exactly one command, optionally prefixed with Action:, with no explanation or markdown. "
    "Action patterns include: look around; look at OBJ; look in OBJ; examine OBJ; inventory; task; "
    "go to LOC; open OBJ; close OBJ; pick up OBJ; put down OBJ; move OBJ to OBJ; "
    "activate OBJ; deactivate OBJ; use OBJ on OBJ; read OBJ; connect OBJ to OBJ; disconnect OBJ; "
    "pour OBJ into OBJ; dunk OBJ into OBJ; mix OBJ; focus on OBJ; eat OBJ; flush OBJ; wait; wait1. "
    "Replace OBJ and LOC with names from the observations."
)


def validate_server_url(value):
    """Require an explicit server reachable from every rollout worker."""
    parsed = urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("ScienceWorld requires an absolute HTTP(S) environment server URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("ScienceWorld server URL must not contain credentials, a query, or a fragment")
    return value.rstrip("/")


class ScienceWorldEnvironment:
    """Own one remote environment; never retry a state-changing request."""

    def __init__(self, client, server_url, task_id, expected_task=None):
        self.client = client
        self.server_url = validate_server_url(server_url)
        if type(task_id) is not int or task_id < 0:
            raise ValueError("ScienceWorld task_id must be a nonnegative integer")
        self.task_id = task_id
        self.expected_task = expected_task
        self.env_id = None
        self.score = 0.0
        self.task = None

    async def _post(self, operation, **payload):
        if self.env_id is not None:
            payload["id"] = self.env_id
        response = await self.client.post(f"{self.server_url}/{operation}", json=payload)
        response.raise_for_status()
        result = response.json()
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(f"ScienceWorld {operation} failed: {result['error']}")
        return result

    async def create(self):
        result = await self._post("create")
        env_id = result.get("id") if isinstance(result, dict) else None
        if type(env_id) is not int or env_id < 0:
            raise ValueError("ScienceWorld create returned an invalid environment ID")
        self.env_id = env_id

    async def reset(self):
        if self.env_id is None:
            raise RuntimeError("Create the ScienceWorld environment before resetting it")
        result = await self._post("reset", data_idx=self.task_id)
        self.task = (result["task_name"], result["var_num"])
        if self.expected_task is not None and self.task != tuple(self.expected_task):
            raise ValueError(f"ScienceWorld task mapping changed for ID {self.task_id}: {self.task}")
        self._read_score(result)
        return result["task_description"] + "\n\n" + result["observation"]

    def _read_score(self, result):
        self.score = float(result["score"])
        if not math.isfinite(self.score) or self.score > 100:
            raise ValueError(f"Invalid ScienceWorld score: {self.score}")

    async def step(self, action):
        result = await self._post("step", action=action)
        self._read_score(result)
        if not isinstance(result["done"], bool):
            raise ValueError("ScienceWorld done must be a boolean")
        won = self.score == 100
        return result["observation"], won, result["done"] or won

    async def close(self):
        if self.env_id is not None:
            await self._post("close")
            self.env_id = None
