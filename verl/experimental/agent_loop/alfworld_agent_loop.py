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
"""ALFWorld multi-turn rollouts with per-trajectory environment ownership."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from uuid import uuid4

import numpy as np

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.experimental.agent_loop.alfworld_env import SYSTEM_PROMPT, ALFWorldProcessEnvironment, parse_action
from verl.utils.profiler import simple_timer


def _merge_rollout_routes(previous, current, token_count):
    """Keep earlier decisions and fill newly forwarded tokens from a full request snapshot."""
    if current is None:
        raise RuntimeError("ALFWorld routing collection requires routed_experts from the rollout server")
    current = np.array(current, dtype=np.int16, copy=True)
    if current.ndim != 3 or current.shape[0] not in (token_count - 1, token_count):
        raise RuntimeError("ALFWorld requires routed_experts aligned to prompt + generated tokens (minus final token)")
    aligned = np.full((token_count, *current.shape[1:]), -1, dtype=np.int16)
    aligned[: len(current)] = current
    if previous is not None:
        if previous.shape[1:] != current.shape[1:] or len(previous) > token_count:
            raise RuntimeError("ALFWorld routing shape changed between turns")
        # A later prefill can recompute old actions, possibly after a weight sync.
        # Preserve the routes that actually produced those actions. Unknown rows
        # (including the previous final token) are filled by the next prefill.
        known = (previous >= 0).all(axis=(1, 2))
        aligned[: len(previous)][known] = previous[known]
    return aligned


class ALFWorldAgentLoop(AgentLoopBase):
    environment_name = "alfworld"
    system_prompt = SYSTEM_PROMPT
    action_parser = staticmethod(parse_action)

    def __init__(self, *args, max_steps=50, max_action_tokens=128, max_concurrent_envs=128, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_steps = int(max_steps)
        self.max_action_tokens = int(max_action_tokens)
        if min(self.max_steps, self.max_action_tokens) < 1:
            raise ValueError("ALFWorld step and action token limits must be positive")
        if type(max_concurrent_envs) is not int or max_concurrent_envs < 1:
            raise ValueError("ALFWorld max_concurrent_envs must be a positive integer")
        # AgentLoop instances are per trajectory; the client is shared by all
        # trajectories in this Ray worker. Bound subprocesses, not just RPCs.
        limiter_name = f"_{self.environment_name}_env_limiter"
        limiter = getattr(self.server_manager, limiter_name, None)
        if limiter is None:
            limiter = (max_concurrent_envs, asyncio.Semaphore(max_concurrent_envs))
            setattr(self.server_manager, limiter_name, limiter)
        if limiter[0] != max_concurrent_envs:
            raise ValueError("ALFWorld trajectories in one worker must share max_concurrent_envs")
        self._env_slots = limiter[1]

    async def run(self, sampling_params, priority=0, **kwargs):
        async with self._env_slots:
            return await self._run_with_environment(sampling_params, priority, **kwargs)

    async def _run_with_environment(self, sampling_params, priority, **kwargs):
        # One executor per trajectory serializes the blocking child-process RPCs.
        # PDDL translation and native state are isolated in the child process.
        with ThreadPoolExecutor(max_workers=1) as executor:

            async def call(fn, *args):
                return await self.loop.run_in_executor(executor, partial(fn, *args))

            env_future = self.loop.run_in_executor(
                executor, partial(ALFWorldProcessEnvironment, kwargs["extra_info"]["game_file"])
            )
            try:
                # Cancellation must not discard the subprocess returned by an
                # in-flight constructor before we can close it.
                env = await asyncio.shield(env_future)
                return await self._run_episode(env, call, sampling_params, int(priority))
            finally:
                env = await env_future
                await call(env.close)

    async def _run_episode(self, env, call, sampling_params, priority):
        initial_observation = await call(env.reset)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": initial_observation},
        ]
        tokens = await self.ct_build_initial_tokens(messages)
        mask, logprobs = [], [] if sampling_params.get("logprobs") else None
        metrics, extra_fields = {}, {}
        collect_routes = self.rollout_config.get("enable_rollout_routing_replay", False)
        routed_experts = None
        sc_topk = self.rollout_config.get("score_centering_topk", 0)
        sc_ids, sc_logps = [], []
        won, turns = False, 0
        request_id = uuid4().hex
        budget = self.rollout_config.response_length
        for _ in range(self.max_steps):
            remaining = budget - len(mask)
            if remaining <= 0:
                break
            params = dict(sampling_params, max_tokens=min(self.max_action_tokens, remaining))
            with simple_timer("generate_sequences", metrics):
                output = await self.server_manager.generate(
                    request_id=request_id, prompt_ids=tokens, sampling_params=params, priority=priority
                )
            if not output.token_ids:
                raise RuntimeError("ALFWorld received an empty model response")
            if logprobs is not None and (output.log_probs is None or len(output.log_probs) != len(output.token_ids)):
                raise RuntimeError("ALFWorld requires aligned rollout log probabilities")
            if collect_routes:
                routed_experts = _merge_rollout_routes(
                    routed_experts, output.routed_experts, len(tokens) + len(output.token_ids)
                )
            merged, mask, logprobs = await self.ct_merge_assistant_token(
                tokens,
                output.token_ids,
                mask,
                logprobs,
                assistant_logprobs=output.log_probs if logprobs is not None else None,
            )
            tokens = merged.token_ids
            if len(mask) > budget:
                raise RuntimeError("ALFWorld generation exceeded the response token budget")
            turn_extra = dict(output.extra_fields or {})
            for key, reduce_version in (("min_global_steps", min), ("max_global_steps", max)):
                version = turn_extra.pop(key, None)
                if version is not None:
                    extra_fields[key] = reduce_version(extra_fields.get(key, version), version)
            if sc_topk:
                ids = turn_extra.pop("sc_topk_ids", None)
                logps = turn_extra.pop("sc_topk_logprobs", None)
                if ids is None or logps is None or len(ids) != len(output.token_ids) or len(logps) != len(ids):
                    raise RuntimeError("Score centering requires sampler top-k probabilities for every action token")
                if merged.removed_prefix_token_count:
                    raise RuntimeError("Score centering cannot remove tokens while appending an action")
                sc_ids.extend(ids)
                sc_logps.extend(logps)
                if len(sc_ids) != len(mask):
                    raise RuntimeError("Score centering action metadata is misaligned")
            extra_fields.update(turn_extra)
            turns += 1
            text = self.tokenizer.decode(output.token_ids, skip_special_tokens=True)
            obs, won, done = await call(env.step, self.action_parser(text))
            messages.append({"role": "assistant", "content": text})
            if done or turns == self.max_steps or len(mask) >= budget:
                break
            updated = messages + [{"role": "user", "content": obs}]
            merged, next_mask, next_logprobs = await self.ct_merge_context_msg(
                messages, updated, tokens, mask, logprobs
            )
            # Keep the last action as the terminal token if there is no room for
            # another observation plus a model action. Never cut an observation.
            if len(next_mask) >= budget:
                break
            if routed_experts is not None and merged.removed_prefix_token_count:
                routed_experts = routed_experts[: -merged.removed_prefix_token_count]
            if sc_topk:
                removed = merged.removed_prefix_token_count
                if removed:
                    sc_ids, sc_logps = sc_ids[:-removed], sc_logps[:-removed]
                added = len(next_mask) - len(sc_ids)
                if added < 0:
                    raise RuntimeError("Score centering context metadata is misaligned")
                sc_ids.extend([[0] * sc_topk for _ in range(added)])
                sc_logps.extend([[float("-inf")] * sc_topk for _ in range(added)])
            tokens, mask, logprobs = merged.token_ids, next_mask, next_logprobs
            messages = updated

        reward_score, reward_extra_info = self._episode_reward(env, won, turns)
        extra_fields.update(
            {
                "turn_scores": [],
                "tool_rewards": [],
                "reward_extra_info": reward_extra_info,
            }
        )
        if sc_topk:
            extra_fields["sc_topk_ids"] = sc_ids
            extra_fields["sc_topk_logprobs"] = sc_logps
        return AgentLoopOutput(
            prompt_ids=tokens[: len(tokens) - len(mask)],
            response_ids=tokens[len(tokens) - len(mask) :],
            response_mask=mask,
            response_logprobs=logprobs,
            routed_experts=routed_experts,
            reward_score=reward_score,
            num_turns=2 * turns,
            metrics=metrics,
            extra_fields=extra_fields,
        )

    def _episode_reward(self, env, won, turns):
        return float(won), {"acc": float(won), "steps": turns}
