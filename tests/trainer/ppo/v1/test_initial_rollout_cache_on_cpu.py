# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.experimental.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop import agent_loop as agent_module
from verl.trainer.ppo.v1 import agent_loop_tq, trainer_base
from verl.trainer.ppo.v1.initial_rollout_cache import PromptCache, initial_cache_directory
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils import tensordict_utils as tu


@pytest.fixture
def config(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    return OmegaConf.create(
        {
            "trainer": {
                "experiment_name": "experiment-A",
                "v1": {"initial_rollout_cache_dir": str(tmp_path / "cache")},
            },
            "skip": {"rollout_tq": {"enable": False}},
            "data": {"train_batch_size": 2, "apply_chat_template_kwargs": {"enable_thinking": True}},
            "actor_rollout_ref": {
                "model": {"path": str(model)},
                "actor": {"megatron": {"router_replay": {"mode": "R3"}}},
                "rollout": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "n": 2,
                    "calculate_log_probs": True,
                    "enable_rollout_routing_replay": True,
                    "agent": {"default_agent_loop": "single_turn_agent"},
                },
            },
        }
    )


def test_only_model_and_inference_settings_affect_directory(config, tmp_path):
    root = initial_cache_directory(config)
    assert root and "experiment-A" not in root
    config.trainer.experiment_name = "experiment-B"
    actor = config.actor_rollout_ref.actor
    actor.megatron.router_replay.mode = "disabled"
    config.data.train_batch_size = 32
    assert initial_cache_directory(config) == root
    config.actor_rollout_ref.rollout.temperature = 0.5
    assert initial_cache_directory(config) != root
    config.actor_rollout_ref.rollout.temperature = 1.0
    config.data.apply_chat_template_kwargs.enable_thinking = False
    assert initial_cache_directory(config) != root
    config.data.apply_chat_template_kwargs.enable_thinking = True
    actor.megatron.use_dist_checkpointing = True
    actor.megatron.dist_checkpointing_path = str(tmp_path)
    weights = tmp_path / "0.distcp"
    weights.write_bytes(b"version1")
    second = initial_cache_directory(config)
    weights.write_bytes(b"version-two")
    assert second and root != second != initial_cache_directory(config)
    config.trainer.v1.initial_rollout_cache_dir = None
    assert initial_cache_directory(config) is None


def _output(session, version=0):
    return AgentLoopOutput(
        prompt_ids=[10],
        response_ids=[20 + session, 30],
        response_mask=[1, 0],
        response_logprobs=[-0.25, 0],
        routed_experts=np.array([[[1, 2]], [[3, 4]]], dtype=np.int32),
        metrics={"generate_sequences": 12.0},
        num_turns=2,
        extra_fields={"min_global_steps": 0, "max_global_steps": version, "last_assistant_response": "answer"},
    )


@pytest.mark.asyncio
async def test_v1_mixed_hits_refill_and_rescore(config, monkeypatch, tmp_path):
    cls = agent_loop_tq.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = object.__new__(cls)
    worker.config = config
    worker.llm_client = worker.tokenizer = worker.processor = worker.hf_model_type = worker.dataset_cls = None
    worker.tools = []
    worker.background_tasks = set()
    worker._cache_io = asyncio.Semaphore(2)
    worker._compute_teacher_logprobs = AsyncMock()
    worker._compute_position_ids = lambda ids, *args: torch.zeros_like(ids)
    worker._rollout_num_experts = 8
    generated, queued = [], {}

    async def generate(params, **kwargs):
        generated.append((kwargs["uid"], kwargs["session_id"]))
        return _output(kwargs["session_id"])

    async def score(outputs, kwargs):
        assert outputs[0].reward_score is None
        assert outputs[0].extra_fields["last_assistant_response"] == "answer"
        outputs[0].reward_score = float(kwargs["index"])

    async def put(keys, fields, tags, **kwargs):
        queued[keys[0]] = fields, tags[0]

    worker._compute_score = score
    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_batch_put", put)
    status = AsyncMock()
    monkeypatch.setattr(agent_loop_tq.tq, "async_kv_put", status)
    monkeypatch.setattr(agent_module.hydra.utils, "instantiate", lambda **kw: SimpleNamespace(run=generate))
    monkeypatch.setattr(agent_module, "rollout_trace_attr", lambda **kwargs: nullcontext())
    monkeypatch.setattr(trainer_base.tq, "kv_batch_put", Mock())
    trainer = SimpleNamespace(
        config=config,
        global_steps=1,
        trainer_mode="separate_async",
        agent_loop_manager=Mock(),
        _initial_cache_dir=initial_cache_directory(config),
        _restored_tq_prompt_count=0,
        _add_prompts_to_generate=Mock(),
    )
    PPOTrainer._add_async_warmup_batches(trainer, 3)
    trainer._add_prompts_to_generate.assert_called_once_with(6)

    async def dispatch(uid, index, question="same", validate=False):
        batch = TensorDict({"index": torch.tensor([index])}, batch_size=[1])
        tu.assign_non_tensor_stack(batch, "uid", [uid])
        tu.assign_non_tensor_stack(batch, "raw_prompt", [[{"role": "user", "content": question}]])
        tu.assign_non_tensor_data(batch, "global_steps", trainer.global_steps)
        PPOTrainer._submit_batch_to_rollout(trainer, batch)
        assert "__initial_cache_dir__" not in trainer_base.tq.kv_batch_put.call_args.kwargs["fields"].keys()
        if validate:
            tu.assign_non_tensor_data(batch, "validate", True)
            config.actor_rollout_ref.rollout.val_kwargs = {"temperature": 1, "top_p": 1, "top_k": -1, "n": 2}
        await worker.generate_sequences(batch)
        await asyncio.gather(*worker.background_tasks)
        assert status.await_args.kwargs["tag"]["status"] == "finished"

    await dispatch("a", 1)
    assert sorted(generated) == [("a", 0), ("a", 1)]
    assert len(list(tmp_path.rglob("*.npz"))) == 2
    await dispatch("b", 2)
    assert len(generated) == 2
    fields, tag = queued["b_0_0"]
    assert tag["min_global_steps"] == tag["max_global_steps"] == 0
    assert tag["global_steps"] == 1
    for field in ("prompts", "responses", "response_mask", "routed_experts", "rollout_log_probs"):
        assert torch.equal(fields[field].unbind()[0], queued["a_0_0"][0][field].unbind()[0])
    assert fields["rm_scores"].unbind()[0][-1].item() == 2
    next(tmp_path.rglob("1.npz")).write_bytes(b"truncated")
    await dispatch("c", 3)
    assert generated[2:] == [("c", 1)]
    await dispatch("d", 4, "different")
    await dispatch("e", 5, validate=True)
    trainer.global_steps = 2
    await dispatch("f", 6)
    assert len(generated) == 9
    assert len(list(tmp_path.rglob("*.npz"))) == 4


@pytest.mark.asyncio
async def test_partial_weight_sync_and_tool_inputs(config, tmp_path):
    prompt = {"agent_name": "codecontests_tool_agent", "raw_prompt": ["hello"], "tools_kwargs": {"test": "a"}}

    def make_cache():
        return PromptCache.create(tmp_path, prompt, {}, 2, config.actor_rollout_ref.rollout, asyncio.Semaphore(1))

    cache = make_cache()
    loop = SimpleNamespace(run=AsyncMock(side_effect=[_output(0, 1), _output(0), _output(0)]))
    for _ in range(3):
        await cache.run(loop, {}, session_id=0)
    assert (cache.saved, cache.hits, loop.run.await_count) == (1, 1, 2)
    prompt["tools_kwargs"]["test"] = "b"
    await make_cache().run(loop, {}, session_id=0)
    assert loop.run.await_count == 3


@pytest.mark.asyncio
async def test_unwritable_cache_keeps_online_result_and_missing_versions_are_not_saved(config, tmp_path):
    root = tmp_path / "file"
    root.write_text("occupied")
    prompt = {"agent_name": "single_turn_agent", "raw_prompt": ["hello"]}
    cache = PromptCache.create(root, prompt, {}, 2, config.actor_rollout_ref.rollout, asyncio.Semaphore(1))
    online = _output(0)
    loop = SimpleNamespace(run=AsyncMock(return_value=online))
    assert await cache.run(loop, {}, session_id=0) is online
    assert cache.hits == cache.saved == 0
    cache = PromptCache.create(tmp_path, prompt, {}, 2, config.actor_rollout_ref.rollout, asyncio.Semaphore(1))
    del online.extra_fields["min_global_steps"]
    assert await cache.run(loop, {}, session_id=0) is online
    assert not list(tmp_path.rglob("*.npz"))


def test_conflicting_whole_step_skip_rejected(config):
    config.skip.rollout_tq.enable = True
    with pytest.raises(ValueError, match="preserve async warmup"):
        initial_cache_directory(config)
