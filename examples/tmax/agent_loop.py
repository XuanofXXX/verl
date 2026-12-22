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
"""Stateful terminal rollouts with final verifier rewards for GRPO."""

import asyncio
import json
import logging
import time
from pathlib import Path
from uuid import uuid4
from weakref import WeakKeyDictionary

import numpy as np
from omegaconf import OmegaConf

from examples.tmax.sandbox import HarborSandbox
from examples.tmax.tasks import BASH_TOOL, parse_command
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput
from verl.experimental.agent_loop.tool_parser import ToolParser
from verl.tools.schemas import OpenAIFunctionToolSchema
from verl.utils.profiler import simple_timer

_worker_slots = WeakKeyDictionary()
logger = logging.getLogger(__name__)


def record_event(env, **event):
    with (env.paths.trial_dir / "trajectory.jsonl").open("a") as log:
        log.write(json.dumps({"time": time.time(), **event}, ensure_ascii=False, default=str) + "\n")


def worker_slots(limit):
    # AgentLoopWorker constructs an agent for EVERY trajectory. The semaphore
    # must live in the worker process/event loop, not in that short-lived agent.
    loop = asyncio.get_running_loop()
    limits = _worker_slots.setdefault(loop, {})
    if limit not in limits:
        limits[limit] = asyncio.Semaphore(limit)
    return limits[limit]


class TMaxAgentLoop(AgentLoopBase):
    def __init__(self, *args, sandbox, max_turns=32, max_concurrent=4, sandbox_backend="docker", **kwargs):
        super().__init__(*args, **kwargs)
        self.sandbox_config = (
            OmegaConf.to_container(sandbox, resolve=True) if OmegaConf.is_config(sandbox) else dict(sandbox)
        )
        # Main-config overrides are serialized to Ray workers; no worker environment lookup.
        overrides = OmegaConf.select(self.config, "tmax.sandbox", default={})
        if OmegaConf.is_config(overrides):
            overrides = OmegaConf.to_container(overrides, resolve=True)
        self.sandbox_config.update(overrides)
        if self.sandbox_config.get("log_dir"):
            self.sandbox_config["log_dir"] = str(Path(self.sandbox_config["log_dir"]).expanduser().resolve())
        self.sandbox_backend = sandbox_backend
        if sandbox_backend == "me2b":
            from examples.tmax.remote_sandbox import RemoteHarborSandbox

            self.sandbox_class = RemoteHarborSandbox
        elif sandbox_backend == "docker":
            self.sandbox_class = HarborSandbox
        else:
            raise ValueError(f"Unknown sandbox backend: {sandbox_backend}")
        self.max_turns = int(max_turns)
        if min(self.max_turns, int(max_concurrent)) < 1:
            raise ValueError("Turn and concurrency limits must be positive")
        self.max_concurrent = int(max_concurrent)
        parser_format = self.rollout_config.get("multi_turn", {}).get("format", "hermes")
        self.parser = ToolParser.get_tool_parser(parser_format, self.tokenizer)
        self.tool_schemas = [OpenAIFunctionToolSchema.model_validate(BASH_TOOL)]

    async def run(self, sampling_params, priority=0, **kwargs):
        info = kwargs["extra_info"]
        async with worker_slots(self.max_concurrent):
            options = dict(self.sandbox_config)
            if kwargs.get("data_source") == "terminal_bench_2":
                # Neither the TMax override nor the generic sandbox cap applies to TB2.
                options.pop("verifier_timeout_override", None)
                options["verifier_timeout"] = None
            if self.sandbox_backend == "me2b" and not options.get("template_pool"):
                if not info.get("template"):
                    raise ValueError("ME2B training data must be qualified on a pinned template")
                options["expected_template"] = info["template"]
            env = self.sandbox_class(info["task_dir"], info["task_sha256"], **options)
            failed = False
            try:
                await env.start()
                record_event(
                    env,
                    event="start",
                    task_dir=info["task_dir"],
                    uid=kwargs.get("uid"),
                    session_id=kwargs.get("session_id"),
                    global_steps=kwargs.get("global_steps"),
                    experiment_name=self.config.get("trainer", {}).get("experiment_name"),
                )
                return await self._episode(env, sampling_params, priority, kwargs)
            except BaseException as exc:
                failed = True
                if hasattr(env, "paths"):
                    try:
                        record_event(env, event="error", error=type(exc).__name__, detail=str(exc))
                    except Exception:
                        logger.exception("Could not persist the original rollout error")
                raise
            finally:
                # Wait for deletion even if rollout generation was cancelled.
                cleanup = asyncio.create_task(env.close())
                try:
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        await cleanup
                        raise
                except Exception:
                    if not failed:
                        raise
                    logger.exception("Sandbox cleanup failed after a rollout error")

    def _record_timeout(self, kwargs, phase):
        # A failed verifier produces no queue row. Preserve its outcome for V1 validation.
        root = self.sandbox_config.get("log_dir")
        if not root or kwargs.get("data_source") != "terminal_bench_2":
            return
        try:
            folder = Path(root) / "timeouts" / str(int(kwargs["global_steps"])) / phase
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{Path(str(kwargs['uid'])).name}_{int(kwargs['session_id'])}").touch()
        except (OSError, KeyError, ValueError):
            logger.warning("Could not record %s timeout", phase, exc_info=True)

    async def _episode(self, env, sampling_params, priority, kwargs):
        deadline = asyncio.get_running_loop().time() + env.episode_timeout
        messages = list(kwargs["raw_prompt"])
        tokens = await self.ct_build_initial_tokens(messages, tools=[BASH_TOOL])
        prompt_len = len(tokens)
        mask, logprobs = [], [] if sampling_params.get("logprobs") else None
        budget = self.rollout_config.response_length
        metrics, extra_fields, routes = {}, {}, None
        request_id, turns, calls = uuid4().hex, 0, 0
        reason = "max_turns"
        completed = None
        for _ in range(self.max_turns):
            if asyncio.get_running_loop().time() >= deadline:
                reason = "episode_timeout"
                break
            remaining = budget - len(mask)
            if remaining <= 0:
                reason = "token_budget"
                break
            params = dict(sampling_params, max_tokens=min(sampling_params.get("max_tokens", remaining), remaining))
            generation_deadline = asyncio.timeout_at(deadline)
            try:
                with simple_timer("generate_sequences", metrics):
                    async with generation_deadline:
                        output = await self.server_manager.generate(
                            request_id=request_id,
                            prompt_ids=tokens,
                            sampling_params=params,
                            priority=priority,
                        )
            except TimeoutError:
                if not generation_deadline.expired():
                    raise
                reason = "episode_timeout"
                break
            if not output.token_ids:
                raise RuntimeError("TMax received an empty model response")
            if logprobs is not None and (output.log_probs is None or len(output.log_probs) != len(output.token_ids)):
                raise RuntimeError("TMax requires aligned rollout log probabilities")
            merged, mask, logprobs = await self.ct_merge_assistant_token(
                tokens,
                output.token_ids,
                mask,
                logprobs,
                assistant_logprobs=output.log_probs if logprobs is not None else None,
            )
            tokens = merged.token_ids
            if len(mask) > budget or len(tokens) - len(mask) != prompt_len:
                raise RuntimeError("TMax token budget/alignment violation")
            # Each vLLM call captures its entire prompt and response except the final
            # sampled token, so the final call also covers previous tool observations.
            routes = output.routed_experts
            if self.rollout_config.get("enable_rollout_routing_replay", False):
                if routes is None or routes.shape[0] != len(tokens) - 1:
                    raise RuntimeError("TMax routing capture must cover the full accumulated trajectory")
            # A single generate() already aggregates partial-rollout versions.
            # Preserve the full episode's range across tool turns as well.
            turn_fields = dict(output.extra_fields or {})
            for key, aggregate in (("min_global_steps", min), ("max_global_steps", max)):
                versions = [value for value in (extra_fields.get(key), turn_fields.get(key)) if value is not None]
                if versions:
                    turn_fields[key] = aggregate(versions)
            extra_fields.update(turn_fields)
            completed = (tokens[:], mask[:], logprobs[:] if logprobs is not None else None)
            turns += 1
            text = self.tokenizer.decode(output.token_ids, skip_special_tokens=False)
            record_event(env, event="assistant", turn=turns, content=text)
            content, tool_calls = await self.parser.extract_tool_calls(output.token_ids, self.tool_schemas)
            assistant = {"role": "assistant", "content": content}
            if not tool_calls and "<tool_call>" not in text:
                reason = "final_answer"
                break
            if len(tool_calls) != 1 or tool_calls[0].name != "bash":
                observation = "Format error: issue exactly one bash tool call."
                assistant = {"role": "assistant", "content": text}
                feedback = {"role": "user", "content": observation}
            else:
                call = tool_calls[0]
                assistant["tool_calls"] = [
                    {
                        "id": f"call_{turns}",
                        "type": "function",
                        "function": {"name": call.name, "arguments": json.loads(call.arguments)},
                    }
                ]
                try:
                    command = parse_command(call.arguments)
                except (ValueError, TypeError) as exc:
                    observation = f"Invalid bash arguments: {exc}"
                else:
                    # Execute the final action even at a turn/token boundary, so its
                    # final state is what the verifier evaluates.
                    time_left = deadline - asyncio.get_running_loop().time()
                    if time_left <= 0:
                        reason = "episode_timeout"
                        break
                    with simple_timer("tool_calls", metrics):
                        observation = json.dumps(await env.execute(command, timeout_sec=time_left), ensure_ascii=False)
                    calls += 1
                feedback = {"role": "tool", "tool_call_id": f"call_{turns}", "content": observation}
            record_event(env, event="feedback", turn=turns, **feedback)
            messages.append(assistant)
            if turns == self.max_turns or len(mask) >= budget:
                reason = "max_turns" if turns == self.max_turns else "token_budget"
                break
            updated = messages + [feedback]
            merged, next_mask, next_logprobs = await self.ct_merge_context_msg(
                messages,
                updated,
                tokens,
                mask,
                logprobs,
                tools=[BASH_TOOL],
            )
            if len(next_mask) >= budget:
                reason = "token_budget"
                break
            tokens, mask, logprobs, messages = merged.token_ids, next_mask, next_logprobs, updated

        if reason == "episode_timeout":
            self._record_timeout(kwargs, "episode")
        if completed is None:
            raise TimeoutError("TMax episode ended before any model response completed")
        # A timed-out generation may follow newly appended tool context. Keep
        # only the last completed assistant boundary, including its aligned
        # logprobs and routing capture, for V1's training output.
        tokens, mask, logprobs = completed
        record_event(env, event="verify", stop_reason=reason, terminal_calls=calls, terminal_turns=turns)
        # Verification owns a separate deadline; solving must not consume it.
        with simple_timer("compute_score", metrics):
            try:
                score = await env.verify()
            except TimeoutError:
                self._record_timeout(kwargs, "verifier")
                raise
        record_event(env, event="completed", stop_reason=reason, reward=score)
        if routes is not None:
            # vLLM may return uint8 routes; the missing-route sentinel must stay signed.
            routes = np.asarray(routes, dtype=np.int16)
            # v1 uses AgentLoopOutput.as_dict(), which otherwise zero-pads the final
            # unforwarded token. Mark it invalid for both replay and drift metrics.
            routes = np.concatenate([routes, np.full_like(routes[:1], -1)], axis=0)
        extra_fields.update(
            {
                "turn_scores": [],
                "tool_rewards": [],
                "reward_extra_info": {"acc": score, "terminal_calls": calls, "terminal_turns": turns},
                "tmax_stop_reason": reason,
                "tmax_trial_dir": str(env.paths.trial_dir),
            }
        )
        return AgentLoopOutput(
            prompt_ids=tokens[:prompt_len],
            response_ids=tokens[prompt_len:],
            response_mask=mask,
            response_logprobs=logprobs,
            routed_experts=routes,
            reward_score=score,
            num_turns=2 * turns,
            metrics=metrics,
            extra_fields=extra_fields,
        )
