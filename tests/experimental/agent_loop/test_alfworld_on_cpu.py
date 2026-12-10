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
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import verl.experimental.agent_loop.alfworld_agent_loop as module
from verl.experimental.agent_loop.agent_loop import DictConfigWrap
from verl.experimental.agent_loop.alfworld_env import ALFWorldEnvironment, parse_action


class Tokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=True, **kwargs):
        tokens = []
        for message in messages:
            tokens += [10] + [ord(c) for c in message["content"]] + [11]
        return tokens + ([12] if add_generation_prompt else [])

    def decode(self, tokens, **kwargs):
        return "".join(chr(t) for t in tokens)


class Environment:
    instances = []

    def __init__(self, game):
        self.game, self.steps, self.closed = game, 0, False
        self.instances.append(self)

    def reset(self):
        return "Task: put apple on table."

    def step(self, action):
        self.steps += 1
        won = self.steps == 2
        return "Observation: apple taken.", won, won

    def close(self):
        self.closed = True


class Server:
    def __init__(self, fail=False):
        self.fail, self.params = fail, []

    async def generate(self, **kwargs):
        if self.fail:
            raise RuntimeError("generation failed")
        self.params.append(kwargs["sampling_params"])
        return SimpleNamespace(token_ids=[97], log_probs=[-0.5], extra_fields={})


def make_agent(budget=100, steps=50, fail=False, replay=False, server=None, max_envs=128):
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "prompt_length": 4096,
                    "response_length": budget,
                    "enable_rollout_routing_replay": replay,
                }
            }
        }
    )
    return module.ALFWorldAgentLoop(
        trainer_config=DictConfigWrap(config=config),
        server_manager=server if server is not None else Server(fail),
        tokenizer=Tokenizer(),
        processor=None,
        dataset_cls=None,
        data_config=DictConfigWrap(config=OmegaConf.create({})),
        max_steps=steps,
        max_concurrent_envs=max_envs,
    )


@pytest.mark.asyncio
async def test_success_masks_observations_and_places_reward(monkeypatch):
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    agent = make_agent()
    result = await agent.run({"logprobs": True}, extra_info={"game_file": "a"})
    assert result.reward_score == 1
    assert result.num_turns == 4
    assert result.response_mask[0] == result.response_mask[-1] == 1
    assert sum(result.response_mask) == 2
    assert 0 in result.response_mask
    assert len(result.response_ids) == len(result.response_mask) == len(result.response_logprobs)
    assert all(p == 0 for p, m in zip(result.response_logprobs, result.response_mask, strict=True) if not m)
    assert result.as_dict()["rm_scores"][-1] == 1
    assert Environment.instances[-1].closed


@pytest.mark.asyncio
async def test_trajectory_tracks_weight_version_range_across_turns(monkeypatch):
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    server = SimpleNamespace(
        generate=AsyncMock(
            side_effect=[
                SimpleNamespace(
                    token_ids=[97], log_probs=[-0.5], extra_fields={"min_global_steps": 2, "max_global_steps": 3}
                ),
                SimpleNamespace(
                    token_ids=[97], log_probs=[-0.5], extra_fields={"min_global_steps": 4, "max_global_steps": 5}
                ),
            ]
        )
    )
    output = await make_agent(server=server).run({"logprobs": True}, extra_info={"game_file": "a"})
    assert output.extra_fields["min_global_steps"] == 2
    assert output.extra_fields["max_global_steps"] == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("budget,steps", [(1, 50), (100, 1), (2, 50)])
async def test_budget_and_step_limit_end_on_action(monkeypatch, budget, steps):
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    result = await make_agent(budget, steps).run({"logprobs": True}, extra_info={"game_file": "a"})
    assert result.reward_score == 0
    assert result.response_mask == [1]
    assert Environment.instances[-1].steps == 1
    assert Environment.instances[-1].closed


@pytest.mark.asyncio
async def test_failure_closes_environment(monkeypatch):
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    with pytest.raises(RuntimeError, match="generation failed"):
        await make_agent(fail=True).run({}, extra_info={"game_file": "a"})
    assert Environment.instances[-1].closed


@pytest.mark.asyncio
async def test_parallel_trajectories_own_environments(monkeypatch):
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    Environment.instances = []
    agent = make_agent()
    results = await asyncio.gather(*[agent.run({}, extra_info={"game_file": "same_game"}) for _ in range(3)])
    assert len(Environment.instances) == 3
    assert all(env.closed and env.steps == 2 for env in Environment.instances)
    assert all(result.reward_score == 1 for result in results)


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_concurrency_limit_is_shared_by_distinct_trajectory_instances(monkeypatch, fail):
    server = Server()
    entered = asyncio.Event()
    release = asyncio.Event()
    active, peak = 0, 0
    Environment.instances = []
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)

    async def episode(self, env, *args):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            entered.set()
        try:
            await release.wait()
            if fail:
                raise RuntimeError("environment failed")
            return "ok"
        finally:
            active -= 1

    monkeypatch.setattr(module.ALFWorldAgentLoop, "_run_episode", episode)
    agents = [make_agent(server=server, max_envs=2) for _ in range(8)]
    tasks = [asyncio.create_task(agent.run({}, extra_info={"game_file": "same"})) for agent in agents]
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert len(Environment.instances) == 2  # Slots are acquired before Popen.
    finally:
        release.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
    assert peak == 2
    assert len(Environment.instances) == 8
    assert all(env.closed for env in Environment.instances)
    if fail:
        assert all(isinstance(result, RuntimeError) for result in results)
    else:
        assert results == ["ok"] * 8


@pytest.mark.asyncio
async def test_cancellation_during_creation_closes_environment_before_releasing_slot(monkeypatch):
    import threading

    started, release = threading.Event(), threading.Event()

    class SlowEnvironment(Environment):
        def __init__(self, game):
            super().__init__(game)
            started.set()
            assert release.wait(timeout=5)

    Environment.instances = []
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", SlowEnvironment)
    agent = make_agent(max_envs=1)
    task = asyncio.create_task(agent.run({}, extra_info={"game_file": "same"}))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert Environment.instances[0].closed
    result = await asyncio.wait_for(agent.run({}, extra_info={"game_file": "same"}), timeout=5)
    assert result.reward_score == 1
    assert Environment.instances[-1].closed


def test_invalid_action_does_not_advance_environment():
    env = ALFWorldEnvironment.__new__(ALFWorldEnvironment)
    env.state = {"feedback": "room", "admissible_commands": ["look"]}
    obs, won, done = env.step("invented action")
    assert "Invalid action" in obs
    assert not won and not done


@pytest.mark.parametrize(
    "text,expected",
    [
        ("look", "look"),
        ("Action: look", "look"),
        ("<think>x</think>look", "look"),
        ("<think>unfinished", ""),
        ("look\nopen fridge", ""),
        ("", ""),
    ],
)
def test_parse_action(text, expected):
    assert parse_action(text) == expected


@pytest.mark.asyncio
async def test_multiturn_routes_preserve_actions_and_fill_observations(monkeypatch):
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    agent = make_agent(replay=True)
    snapshots = []

    async def generate(**kwargs):
        # Different routes on each turn expose accidental replacement of the
        # first action by a later prefill. uint8 mirrors vLLM's output.
        marker = len(snapshots) + 1
        routes = np.full((len(kwargs["prompt_ids"]) + 1, 2, 2), marker, dtype=np.uint8)
        snapshots.append(routes)
        return SimpleNamespace(token_ids=[97, 98], log_probs=[-0.5] * 2, extra_fields={}, routed_experts=routes)

    agent.server_manager.generate = generate
    result = await agent.run({"logprobs": True}, extra_info={"game_file": "a"})
    routes = result.routed_experts
    assert routes.shape == (len(result.prompt_ids) + len(result.response_ids), 2, 2)
    assert np.all(routes[: len(snapshots[0])] == 1)
    assert np.all(routes[len(snapshots[0]) : -1] == 2)
    assert np.all(routes[-1] == -1)
    # V1 stores this dictionary in TransferQueue, indexed by input_ids.
    fields = result.as_dict()
    assert fields["routed_experts"].dtype == torch.int16
    assert torch.equal(fields["routed_experts"], torch.from_numpy(routes))
    assert Environment.instances[-1].closed


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", [None, np.zeros((1, 2, 2), dtype=np.uint8)])
async def test_missing_or_misaligned_routes_fail_and_close_environment(monkeypatch, invalid):
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    agent = make_agent(replay=True)

    async def generate(**kwargs):
        return SimpleNamespace(token_ids=[97], log_probs=[-0.5], extra_fields={}, routed_experts=invalid)

    agent.server_manager.generate = generate
    with pytest.raises(RuntimeError, match="routed_experts"):
        await agent.run({"logprobs": True}, extra_info={"game_file": "a"})
    assert Environment.instances[-1].closed


@pytest.mark.asyncio
async def test_routes_stay_aligned_when_observation_exceeds_budget(monkeypatch):
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    agent = make_agent(budget=3, replay=True)

    async def generate(**kwargs):
        return SimpleNamespace(
            token_ids=[97],
            log_probs=[-0.5],
            extra_fields={},
            routed_experts=np.ones((len(kwargs["prompt_ids"]), 2, 2), dtype=np.uint8),
        )

    agent.server_manager.generate = generate
    result = await agent.run({"logprobs": True}, extra_info={"game_file": "a"})
    assert result.response_mask == [1]
    assert len(result.routed_experts) == len(result.prompt_ids) + 1
    assert np.all(result.routed_experts[-1] == -1)


@pytest.mark.asyncio
async def test_routes_reach_v1_transfer_queue(monkeypatch):
    from verl.trainer.ppo.v1 import agent_loop_tq

    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    agent = make_agent(steps=1, replay=True)

    async def generate(**kwargs):
        return SimpleNamespace(
            token_ids=[97, 98],
            log_probs=[-0.5] * 2,
            extra_fields={},
            routed_experts=np.ones((len(kwargs["prompt_ids"]) + 1, 2, 2), dtype=np.uint8),
        )

    agent.server_manager.generate = generate
    output = await agent.run({"logprobs": True}, extra_info={"game_file": "a"})
    publish = AsyncMock()
    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", publish)
    worker = SimpleNamespace(
        _compute_score=AsyncMock(),
        _compute_teacher_logprobs=AsyncMock(),
        _compute_multi_modal_inputs=lambda *args: None,
        _compute_position_ids=lambda ids, *args: torch.arange(ids.shape[-1]).unsqueeze(0),
        _rollout_num_experts=4,
    )
    worker_class = agent_loop_tq.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    await worker_class._agent_loop_postprocess(worker, output, validate=False, uid="game", session_id=0, global_steps=1)
    saved = publish.call_args.kwargs
    assert saved["partition_id"] == "train"
    fields = saved["fields"]
    routes = fields["routed_experts"][0]
    assert routes.shape[0] == fields["input_ids"][0].shape[0]
    assert torch.equal(routes, torch.from_numpy(output.routed_experts))
    assert (routes[-1] == -1).all()
    assert fields["routed_expert_load_counts"][0].sum() > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("empty", [True, False])
async def test_bad_generation_is_not_a_zero_reward(monkeypatch, empty):
    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    agent = make_agent()

    async def generate(**kwargs):
        return SimpleNamespace(token_ids=[] if empty else [97], log_probs=None, extra_fields={})

    agent.server_manager.generate = generate
    with pytest.raises(RuntimeError, match="empty model response" if empty else "aligned rollout"):
        await agent.run({"logprobs": True}, extra_info={"game_file": "a"})
    assert Environment.instances[-1].closed


def test_real_environment_subprocesses():
    """Opt-in integration test against an official downloaded game."""
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from verl.experimental.agent_loop.alfworld_env import ALFWorldProcessEnvironment

    game = os.environ.get("ALFWORLD_TEST_GAME")
    if not game:
        pytest.skip("Set ALFWORLD_TEST_GAME to an official game.tw-pddl")
    walkthrough = json.loads(Path(game).read_text())["walkthrough"]

    def play(_):
        env = ALFWorldProcessEnvironment(game)
        try:
            initial = env.reset()
            assert "Available actions:" in initial
            invalid, won, done = env.step("invalid command")
            assert "Invalid action" in invalid and not won and not done
            # Official walkthrough is only used by this integration test.
            for action in walkthrough:
                _, won, done = env.step(action)
            assert won and done
            return initial
        finally:
            env.close()
            assert env.process.poll() is not None

    with ThreadPoolExecutor(max_workers=2) as pool:
        observations = list(pool.map(play, range(2)))
    assert observations[0] == observations[1]


@pytest.mark.asyncio
async def test_score_centering_multiturn_distributions_reach_v1_queue(monkeypatch):
    from verl.trainer.ppo.v1 import agent_loop_tq

    monkeypatch.setattr(module, "ALFWorldProcessEnvironment", Environment)
    agent = make_agent()
    agent.rollout_config.score_centering_topk = 2
    calls = 0

    async def generate(**kwargs):
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            token_ids=[97],
            log_probs=[-0.5],
            routed_experts=None,
            num_preempted=0,
            stop_reason="completed",
            extra_fields={"sc_topk_ids": [[calls, calls + 10]], "sc_topk_logprobs": [[-0.5, -1.5]]},
        )

    from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient, LLMServerClient

    async def server_generate(self, **kwargs):
        return await generate(**kwargs)

    monkeypatch.setattr(LLMServerClient, "generate", server_generate)
    agent.server_manager = FullyAsyncLLMServerClient(
        config=OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "rollout": {
                        "name": "vllm",
                        "response_length": 100,
                        "score_centering_topk": 2,
                    }
                }
            }
        ),
        load_balancer_handle=None,
    )
    output = await agent.run({"logprobs": True}, extra_info={"game_file": "a"})
    publish = AsyncMock()
    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", publish)
    worker = SimpleNamespace(
        _compute_score=AsyncMock(),
        _compute_teacher_logprobs=AsyncMock(),
        _compute_multi_modal_inputs=lambda *args: None,
        _compute_position_ids=lambda ids, *args: torch.arange(ids.shape[-1]).unsqueeze(0),
    )
    worker_class = agent_loop_tq.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    await worker_class._agent_loop_postprocess(worker, output, validate=False, uid="game", session_id=0, global_steps=1)
    fields = publish.call_args.kwargs["fields"]
    ids, logps = fields["sc_topk_ids"][0], fields["sc_topk_logprobs"][0]
    prompt_len = len(output.prompt_ids)
    assert len(ids) == len(fields["input_ids"][0])
    predicted_mask = torch.tensor([0] * (prompt_len - 1) + output.response_mask + [0]).bool()
    assert ids[predicted_mask].tolist() == [[1, 11], [2, 12]]
    assert torch.isneginf(logps[~predicted_mask]).all()
    assert "sc_topk_ids" not in output.as_dict()["extra_fields"]
