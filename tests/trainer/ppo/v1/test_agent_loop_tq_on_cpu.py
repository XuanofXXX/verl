# Copyright 2024 Bytedance Ltd. and/or its affiliates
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
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.trainer.ppo.v1 import agent_loop_tq as module
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, _settle_session_tasks
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer


def test_settle_session_tasks_waits_for_siblings_after_failure():
    async def run():
        settled = asyncio.Event()

        async def fail():
            raise RuntimeError("session failed")

        async def finish_later():
            await asyncio.sleep(0.01)
            settled.set()

        tasks = [asyncio.create_task(fail()), asyncio.create_task(finish_later())]
        errors = await _settle_session_tasks(tasks)

        assert settled.is_set()
        assert all(task.done() for task in tasks)
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)

    asyncio.run(run())


@pytest.mark.parametrize("batch_sizes", [[1] * 32, [2] * 16, [3] * 8, [32, 1, 1, 1, 1, 1, 1, 1, 1]])
def test_small_refills_rotate_across_all_agent_workers(monkeypatch, batch_sizes):
    seen = [[] for _ in range(8)]
    manager = AgentLoopManagerTQ.__new__(AgentLoopManagerTQ)
    manager._next_worker = 0
    manager.rollout_config = SimpleNamespace(name="vllm", scheduling_policy="fcfs")
    manager.agent_loop_workers = [
        SimpleNamespace(
            generate_sequences=SimpleNamespace(remote=lambda batch, i=i: seen[i].extend(batch["index"].tolist()))
        )
        for i in range(8)
    ]
    monkeypatch.setattr(module.ray, "get", lambda refs: refs)
    offset = 0
    for size in batch_sizes:
        batch = TensorDict({"index": torch.arange(offset, offset + size)}, batch_size=[size])
        manager.generate_sequences(batch)
        offset += size
    assert sorted(index for worker in seen for index in worker) == list(range(offset))
    assert {len(worker) for worker in seen} == {offset // 8}
    # 32 single-prompt calls previously all went to worker 0: 1024 ALFWorld
    # children at rollout.n=32. Balanced dispatch gives 128 per worker.
    if offset == 32:
        assert [len(worker) * 32 for worker in seen] == [128] * 8
    manager.generate_sequences(TensorDict({}, batch_size=[0]))


@pytest.mark.asyncio
async def test_prompt_priorities_survive_sharding_sessions_and_refill(monkeypatch):
    manager = AgentLoopManagerTQ.__new__(AgentLoopManagerTQ)
    manager._next_worker = 0
    manager._next_prompt_priority = 1
    manager.rollout_config = SimpleNamespace(name="vllm", scheduling_policy="priority", n=3)
    chunks = []
    manager.agent_loop_workers = [
        SimpleNamespace(generate_sequences=SimpleNamespace(remote=chunks.append)) for _ in range(2)
    ]
    monkeypatch.setattr(module.ray, "get", lambda refs: refs)
    for size in (4, 1, 1):
        manager.generate_sequences(TensorDict({"index": torch.arange(size)}, batch_size=[size]))
    priorities = [row["priority"] for chunk in chunks for row in chunk.unbind(0)]
    assert priorities == list(range(1, 7))

    explicit = TensorDict({"priority": torch.tensor([77])}, batch_size=[1])
    manager.generate_sequences(explicit)
    assert chunks[-1]["priority"].item() == 77
    manager.rollout_config.scheduling_policy = "fcfs"
    manager.generate_sequences(TensorDict({"index": torch.arange(1)}, batch_size=[1]))
    assert "priority" not in chunks[-1]

    seen = []

    async def run_session(*args, session_id, priority, **kwargs):
        seen.append((session_id, priority))

    async def put(**kwargs):
        pass

    monkeypatch.setattr(module.tq, "async_kv_put", put)
    worker = SimpleNamespace(
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=manager.rollout_config)),
        _run_agent_loop=run_session,
    )
    worker_cls = module.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    await worker_cls._run_prompt(worker, {"uid": "group", "priority": priorities[-1]}, {}, {"validate": False})
    assert sorted(seen) == [(0, 6), (1, 6), (2, 6)]


def test_running_progress_counts_sessions_once():
    sampler = ReplayBuffer.__new__(ReplayBuffer)
    sampler.running_keys = {"train": {"a", "b", "c"}}
    sampler.partitions = {"train": dict.fromkeys(["a_0_0", "a_0_1", "a_1_0", "b_0_0", "finished_0_0"])}
    assert sampler._running_group_progress("train") == {0: 1, 1: 1, 2: 1}


@pytest.mark.asyncio
async def test_deterministic_siblings_have_distinct_request_ids():
    from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop

    generate = AsyncMock(side_effect=RuntimeError("stop after dispatch"))
    loop = SimpleNamespace(
        rollout_config=SimpleNamespace(full_determinism=True, scheduling_policy="priority", name="vllm"),
        process_multi_modal_info=AsyncMock(return_value={}),
        _get_mm_processor_kwargs=Mock(return_value=None),
        _assert_mm_supported=Mock(),
        ct_build_initial_tokens=AsyncMock(return_value=[1]),
        build_sglang_video_payload=Mock(return_value=None),
        server_manager=SimpleNamespace(generate=generate),
    )
    for session in (0, 1):
        with pytest.raises(RuntimeError, match="stop after dispatch"):
            await SingleTurnAgentLoop.run(loop, {}, raw_prompt=[], priority=7, session_id=session)
    assert [(c.kwargs["priority"], c.kwargs["request_id"]) for c in generate.await_args_list] == [
        (7, "det-7-0"),
        (7, "det-7-1"),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("partition", ["train", "val"])
async def test_failed_sessions_reach_v1_sampler_before_partial_batch_can_train(monkeypatch, partition):
    from verl.trainer.ppo.v1 import replay_buffer as replay_module

    tags = {"is_prompt": True, "global_steps": 1}
    completed = []

    async def put(*, key, partition_id, tag):
        assert key == "broken" and partition_id == partition
        if tag["status"] == "failure":
            assert len(completed) == 3  # No sibling can write after terminal publication.
        tags.update(tag)

    async def run_session(*args, session_id, **kwargs):
        try:
            await asyncio.sleep(0)
            if session_id == 1:
                raise ValueError("environment pipe failed")
        finally:
            completed.append(session_id)

    worker = SimpleNamespace(
        config=OmegaConf.create({"actor_rollout_ref": {"rollout": {"n": 3, "val_kwargs": {"n": 3}}}}),
        _run_agent_loop=run_session,
    )
    monkeypatch.setattr(module.tq, "async_kv_put", put)
    worker_cls = module.AgentLoopWorkerTQ.__ray_metadata__.modified_class
    await worker_cls._run_prompt(worker, {"uid": "broken"}, {}, {"validate": partition == "val"})
    assert tags["failed_sessions"] == 1
    assert tags["expected_sessions"] == 3
    assert tags["error"] == "ValueError: environment pipe failed"

    # Simulate two successful siblings already stored in TransferQueue. A
    # failed group must not become a two-sample GRPO group plus padding.
    monkeypatch.setattr(
        replay_module.tq,
        "kv_list",
        lambda: {partition: {"broken": tags, "broken_0_0": {}, "broken_2_0": {}}},
    )
    sampler = ReplayBuffer(
        trainer_mode="sync",
        trainer_config={},
        max_off_policy_threshold=None,
        max_off_policy_strategy="drop",
        sampler_kwargs={"fail_on_rollout_error": True},
    )
    with pytest.raises(RuntimeError, match="failed_sessions=1/3.*environment pipe failed"):
        sampler.sample(global_steps=1, partition_id=partition, batch_size=1)
