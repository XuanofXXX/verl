# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise ScienceWorld HTTP ownership, partial credit, and rollout integration."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from datasets import Dataset, concatenate_datasets
from omegaconf import OmegaConf

import examples.scienceworld.agent_loop as module
from examples.scienceworld.environment import ScienceWorldEnvironment
from examples.scienceworld.prepare_data import build_rows, read_task_ids
from verl.experimental.agent_loop.agent_loop import DictConfigWrap


class Simulator:
    def __init__(self, error=None):
        self.calls = []
        self.steps = 0
        self.error = error

    async def handle(self, request):
        operation = request.url.path.rsplit("/", 1)[-1]
        body = json.loads(request.content)
        self.calls.append((operation, body))
        if operation == "create":
            return httpx.Response(200, json={"id": 7})
        assert body["id"] == 7
        if operation == "reset":
            return httpx.Response(
                200,
                json={
                    "task_name": "boil",
                    "var_num": body["data_idx"],
                    "task_description": "Boil water.",
                    "observation": "You see a stove.",
                    "score": 0,
                    "done": False,
                },
            )
        if operation == "step":
            self.steps += 1
            if self.error:
                return httpx.Response(200, json={"error": self.error})
            return httpx.Response(
                200,
                json={"observation": "The water is heating.", "score": 40 if self.steps == 1 else 100, "done": False},
            )
        assert operation == "close"
        return httpx.Response(200, json=True)


class Tokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=True, **kwargs):
        return [ord(c) for message in messages for c in message["content"]] + ([1] if add_generation_prompt else [])

    def decode(self, tokens, **kwargs):
        return "".join(chr(t) for t in tokens)


class Server:
    def __init__(self, fail=False):
        self.fail = fail

    async def generate(self, **kwargs):
        if self.fail:
            raise RuntimeError("inference failed")
        tokens = [ord(c) for c in "Action: look around"]
        return SimpleNamespace(token_ids=tokens, log_probs=[-0.5] * len(tokens), extra_fields={})


def agent_config():
    return OmegaConf.create({"actor_rollout_ref": {"rollout": {"prompt_length": 4096, "response_length": 2048}}})


def task_info():
    return {
        "scienceworld_server": "http://simulator:36001",
        "scienceworld_task_id": 12,
        "scienceworld_task_name": "boil",
        "scienceworld_variation": 12,
    }


@pytest.fixture
def simulator(monkeypatch):
    simulator = Simulator()
    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        module.httpx,
        "AsyncClient",
        lambda **kwargs: client_class(transport=httpx.MockTransport(simulator.handle), **kwargs),
    )
    return simulator


def make_agent(steps=100, fail=False):
    return module.ScienceWorldAgentLoop(
        trainer_config=DictConfigWrap(agent_config()),
        server_manager=Server(fail),
        tokenizer=Tokenizer(),
        processor=None,
        dataset_cls=None,
        data_config=DictConfigWrap(OmegaConf.create({})),
        max_steps=steps,
        max_concurrent_envs=2,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("steps,score,success", [(1, 0.4, 0), (100, 1.0, 1)])
async def test_rollout_preserves_partial_score_success_and_token_masks(simulator, steps, score, success):
    output = await make_agent(steps).run({"logprobs": True}, extra_info=task_info())
    assert output.reward_score == score
    assert output.extra_fields["reward_extra_info"]["acc"] == success
    assert output.extra_fields["reward_extra_info"]["scienceworld_score"] == score * 100
    assert output.response_mask[-1] == 1
    assert len(output.response_mask) == len(output.response_ids) == len(output.response_logprobs)
    if success:
        assert 0 in output.response_mask
    assert all(
        value == 0 for value, mask in zip(output.response_logprobs, output.response_mask, strict=True) if not mask
    )
    assert simulator.calls[0][0] == "create" and simulator.calls[-1][0] == "close"
    assert all(body["action"] == "look around" for op, body in simulator.calls if op == "step")


@pytest.mark.asyncio
@pytest.mark.parametrize("inference_error", [True, False])
async def test_failures_are_not_scored_as_zero_and_close_environment(simulator, inference_error):
    if not inference_error:
        simulator.error = "JVM unavailable"
    with pytest.raises(RuntimeError, match="inference failed|JVM unavailable"):
        await make_agent(fail=inference_error).run({}, extra_info=task_info())
    assert simulator.calls[-1][0] == "close"
    assert simulator.steps == (0 if inference_error else 1)  # No retry of a state-changing action.


@pytest.mark.asyncio
async def test_changed_task_mapping_fails_before_model_generation(simulator):
    info = task_info() | {"scienceworld_task_name": "melt"}
    with pytest.raises(ValueError, match="task mapping changed"):
        await make_agent().run({}, extra_info=info)
    assert [op for op, _ in simulator.calls] == ["create", "reset", "close"]


@pytest.mark.asyncio
async def test_cancellation_during_create_still_closes_remote_jvm(monkeypatch):
    simulator = Simulator()
    creating, release = asyncio.Event(), asyncio.Event()

    async def handle(request):
        if request.url.path == "/create":
            creating.set()
            await release.wait()
        return await simulator.handle(request)

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        module.httpx, "AsyncClient", lambda **kw: client_class(transport=httpx.MockTransport(handle), **kw)
    )
    task = asyncio.create_task(make_agent().run({}, extra_info=task_info()))
    await asyncio.wait_for(creating.wait(), timeout=5)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert [op for op, _ in simulator.calls] == ["create", "close"]


@pytest.mark.asyncio
async def test_prepare_rows_record_identity_and_merge_with_alfworld(simulator):
    async with httpx.AsyncClient() as client:
        rows = await build_rows([12, 13], "http://simulator:36001", client)
    assert rows[1]["extra_info"]["scienceworld_variation"] == 13
    assert all(row["agent_name"] == "scienceworld" for row in rows)
    alfworld = rows[0] | {
        "agent_name": "alfworld",
        "data_source": "alfworld/valid_unseen",
        "extra_info": {"index": 1, "split": "valid_unseen", "game_file": "/shared/game.tw-pddl"},
    }
    combined = concatenate_datasets([Dataset.from_list([alfworld]), Dataset.from_list(rows)])
    assert combined[0]["extra_info"]["game_file"] == "/shared/game.tw-pddl"
    assert combined[1]["extra_info"]["scienceworld_task_name"] == "boil"
    assert combined[1]["extra_info"]["scienceworld_server"] == "http://simulator:36001"


@pytest.mark.parametrize("records", [[], [{"item_id": "webshop_1"}], [{"item_id": "sciworld_1"}] * 2])
def test_prepare_rejects_wrong_or_duplicate_task_ids(tmp_path, records):
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps(records))
    with pytest.raises(ValueError):
        read_task_ids(path)


@pytest.mark.asyncio
async def test_negative_terminal_score_is_not_success(simulator):
    async with httpx.AsyncClient() as client:
        env = ScienceWorldEnvironment(client, "http://simulator:36001", 12)
        env.score = -100
        score, extra = make_agent()._episode_reward(env, False, 3)
        assert score == 0 and extra["acc"] == 0
        assert extra["scienceworld_score"] == -100
