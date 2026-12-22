# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""ScienceWorld validation using the trainer's existing rollout model."""

import asyncio
import math

import httpx

from examples.scienceworld.environment import SYSTEM_PROMPT, ScienceWorldEnvironment
from verl.experimental.agent_loop.alfworld_agent_loop import ALFWorldAgentLoop


class ScienceWorldAgentLoop(ALFWorldAgentLoop):
    """Reuse ALFWorld's token accounting and route alignment with a remote simulator."""

    environment_name = "scienceworld"
    system_prompt = SYSTEM_PROMPT

    def __init__(self, *args, request_timeout=120, **kwargs):
        super().__init__(*args, **kwargs)
        self.request_timeout = float(request_timeout)
        if not math.isfinite(self.request_timeout) or self.request_timeout <= 0:
            raise ValueError("ScienceWorld request_timeout must be finite and positive")

    async def _run_with_environment(self, sampling_params, priority, **kwargs):
        info = kwargs["extra_info"]
        async with httpx.AsyncClient(timeout=self.request_timeout, trust_env=False) as client:
            env = ScienceWorldEnvironment(
                client,
                info["scienceworld_server"],
                info["scienceworld_task_id"],
                expected_task=(info["scienceworld_task_name"], info["scienceworld_variation"]),
            )

            async def call(fn, *args):
                return await fn(*args)

            creation = asyncio.create_task(env.create())
            try:
                # Obtain the environment ID before cancellation can discard it.
                await asyncio.shield(creation)
                return await self._run_episode(env, call, sampling_params, int(priority))
            finally:
                try:
                    await creation
                finally:
                    await env.close()

    def _episode_reward(self, env, won, turns):
        # ScienceWorld emits a final score in [0, 100], or a negative failure score.
        # Keep binary success separate from partial credit for V1's pass@k metrics.
        return max(0.0, env.score) / 100, {
            "acc": float(won),
            "steps": turns,
            "scienceworld_score": env.score,
        }
