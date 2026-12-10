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
"""Real tool loop/parser/CT/runner/reward, with a scripted CPU model transport."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from examples.codecontests.multiturn_reward import compute_score
from verl import DataProto
from verl.experimental.agent_loop.tool_agent_loop import ToolAgentLoop
from verl.experimental.agent_loop.tool_parser import HermesToolParser
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager
from verl.tools.tool_registry import initialize_tools_from_config
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder
from verl.workers.rollout.replica import TokenOutput

ROOT = Path(__file__).resolve().parents[3]


class CharacterTokenizer:
    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, add_generation_prompt=False, **kwargs):
        text = "".join(f"[{m['role']}]" + m.get("content", "") + "[/end]" for m in messages)
        return self.encode(text + ("[assistant]" if add_generation_prompt else ""))


async def run_loop(responses, response_length=12000):
    tokenizer = CharacterTokenizer()
    tool = initialize_tools_from_config(ROOT / "examples/codecontests/tools.yaml")[0]
    prompts = []
    remaining = iter(responses)

    async def generate(**kwargs):
        prompts.append(tokenizer.decode(kwargs["prompt_ids"]))
        ids = tokenizer.encode(next(remaining))
        assert kwargs["priority"] == 7
        if len(prompts) > 1:
            assert kwargs["sampling_params"]["max_tokens"] == response_length - (len(prompts[-1]) - len(prompts[0]))
        routes = np.full((len(prompts[-1]) + len(ids) - 1, 1, 1), len(prompts))
        return TokenOutput(token_ids=ids, log_probs=[-0.1] * len(ids), routed_experts=routes)

    # Skip only heavyweight model/dataset wiring; exercise the production state machine and CT.
    loop = ToolAgentLoop.__new__(ToolAgentLoop)
    loop.loop = asyncio.get_running_loop()
    loop.tokenizer = tokenizer
    loop.processor = None
    loop.mm_processor_kwargs = {}
    loop.rollout_config = SimpleNamespace(full_determinism=False, prompt_length=8192)
    loop.server_manager = SimpleNamespace(generate=generate)
    loop.continuous_token_builder = ContinuousTokenBuilder(tokenizer)
    loop.tools = {tool.name: tool}
    loop.tool_schemas = [tool.tool_schema.model_dump()]
    loop.tool_parser = HermesToolParser(tokenizer)
    loop.tool_parser_name = "hermes"
    loop.max_user_turns = None
    loop.max_assistant_turns = 3
    loop.max_parallel_calls = 1
    loop.max_tool_response_length = 16384
    loop.tool_response_truncate_side = "middle"
    loop.response_length = response_length
    loop.emit_last_assistant_response = True
    output = await loop.run(
        {},
        priority=7,
        raw_prompt=[{"role": "user", "content": "Add two integers."}],
        tools_kwargs={
            tool.name: {"create_kwargs": {"public_tests": {"inputs": ["2 3\n"], "outputs": ["5\n"]}}},
        },
    )
    assert not tool.instances
    return output, prompts


def tool_call(code):
    return "<tool_call>" + json.dumps({"name": "run_codecontests_tests", "arguments": {"code": code}}) + "</tool_call>"


def test_wrong_code_feedback_repair_and_loss_mask():
    turns = [
        tool_call("raise ValueError('repair me')"),
        tool_call("print(sum(map(int, input().split())))"),
        "```python\nprint(sum(map(int, input().split())))\n```",
    ]
    output, prompts = asyncio.run(run_loop(turns))
    assert len(output.routed_experts) == len(output.prompt_ids) + len(output.response_ids) - 1
    assert np.all(output.routed_experts[: len(prompts[0]) + len(turns[0]) - 1] == 1)
    assert set(output.routed_experts.flatten()) == {1, 2, 3}
    assert "ValueError: repair me" in prompts[1]
    assert '"all_passed": true' in prompts[2]
    assert output.extra_fields["last_assistant_response"] == turns[-1]
    assert output.extra_fields["codecontests_tool_calls"] == 2
    trained = "".join(chr(token) for token, mask in zip(output.response_ids, output.response_mask, strict=True) if mask)
    assert trained == "".join(turns)
    assert 0 in output.response_mask
    assert all(p == 0.0 for p, m in zip(output.response_logprobs, output.response_mask, strict=True) if not m)
    result = compute_score(
        "codecontests",
        "ignored full transcript",
        {
            "inputs": ["2 3\n", "19 23\n"],
            "outputs": ["5", "42"],
        },
        output.extra_fields,
    )
    assert result["score"] == 1

    mask = torch.tensor([output.response_mask] * 2)
    rewards = torch.zeros_like(mask, dtype=torch.float32)
    rewards[0, -1] = 1
    advantages, _ = compute_grpo_outcome_advantage(rewards, mask, np.array(["same_problem"] * 2))
    assert torch.all(advantages[mask == 0] == 0)
    assert torch.all(advantages[0][mask[0] == 1] > 0)
    assert torch.all(advantages[1][mask[1] == 1] < 0)


def test_final_tool_call_at_turn_limit_is_not_scored_as_submission():
    output, _ = asyncio.run(run_loop([tool_call("print(5)")] * 3))
    assert output.extra_fields["codecontests_tool_calls"] == 2
    assert compute_score("codecontests", "", {"inputs": [""], "outputs": ["5"]}, output.extra_fields)["score"] == 0


def test_response_budget_cannot_score_untrained_suffix():
    output, _ = asyncio.run(run_loop(["```python\nprint(5)\n```"], response_length=8))
    assert len(output.response_ids) == 8
    assert output.extra_fields["last_assistant_response"] == ""
    assert output.extra_fields["last_assistant_response_truncated"]


def test_config_composes_and_selects_custom_reward():
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_codecontests_multiturn")
    assert config.reward.custom_reward_function.path.endswith("/examples/codecontests/multiturn_reward.py")
    assert config.actor_rollout_ref.rollout.multi_turn.max_assistant_turns == 3
    assert config.actor_rollout_ref.rollout.agent.default_agent_loop == "codecontests_tool_agent"
    assert config.algorithm.adv_estimator == "grpo"


def test_reward_manager_forwards_last_assistant_metadata():
    async def drive():
        output, _ = await run_loop([tool_call("print(0)"), "```python\nprint(5)\n```"])
        manager = NaiveRewardManager.__new__(NaiveRewardManager)
        manager.loop = asyncio.get_running_loop()
        manager.tokenizer = CharacterTokenizer()
        manager.compute_score = compute_score
        manager.is_async_reward_score = False
        manager.reward_router_address = None
        data = DataProto.from_dict(
            tensors={
                "responses": torch.tensor([output.response_ids]),
                "attention_mask": torch.ones(1, len(output.response_ids), dtype=torch.int64),
            },
            non_tensors={
                "data_source": np.array(["codecontests"], dtype=object),
                "reward_model": np.array([{"ground_truth": {"inputs": [""], "outputs": ["5"]}}], dtype=object),
                "extra_info": np.array([{}], dtype=object),
                "tool_extra_fields": np.array([output.extra_fields], dtype=object),
            },
        )
        result = await manager.run_single(data)
        assert result["reward_score"] == 1
        assert result["reward_extra_info"]["tool_calls"] == 1

    asyncio.run(drive())
