# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise V1's real reward data construction through the local evaluator."""

import asyncio
from types import SimpleNamespace

import pytest
import torch

from examples.codecontests.local_reward import compute_score
from examples.codecontests.multiturn_reward import compute_score as score_multiturn
from verl.experimental.agent_loop import AgentLoopOutput
from verl.experimental.reward_loop.reward_manager.dapo import DAPORewardManager
from verl.experimental.reward_loop.reward_manager.naive import NaiveRewardManager
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ


@pytest.mark.parametrize("manager_cls", [NaiveRewardManager, DAPORewardManager])
def test_v1_reward_uid_reaches_evaluator_logs(caplog, manager_cls):
    async def drive():
        manager = manager_cls.__new__(manager_cls)
        manager.overlong_buffer_cfg = None
        manager.loop = asyncio.get_running_loop()
        manager.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "```python\nprint(5)\n```")
        manager.compute_score = compute_score
        manager.is_async_reward_score = False
        manager.reward_router_address = None

        # Keep V1's inherited _compute_score and reward manager;
        # replace only the Ray transport and model position-id helpers.
        cls = AgentLoopWorkerTQ.__ray_metadata__.modified_class
        worker = cls.__new__(cls)
        worker.config = SimpleNamespace(reward={})
        worker.reward_loop_worker_handles = [SimpleNamespace(compute_score=SimpleNamespace(remote=manager.run_single))]
        worker._compute_multi_modal_inputs = lambda *args: None
        worker._get_mm_processor_kwargs = lambda *args: {}
        worker._compute_position_ids = lambda ids, *args: torch.zeros_like(ids)
        shared_info = {"index": 42}
        kwargs = {
            "uid": "v1-diagnostic-uid",
            "session_id": 7,
            "data_source": "codecontests",
            "reward_model": {"ground_truth": {"inputs": [""], "outputs": ["5"]}},
            "extra_info": shared_info,
        }
        output = AgentLoopOutput(prompt_ids=[1], response_ids=[2], response_mask=[1], num_turns=1, metrics={})
        await worker._compute_score([output], kwargs=kwargs)
        assert output.reward_score == 1
        assert output.extra_fields["reward_extra_info"]["execution_seconds"] >= 0
        if manager_cls is DAPORewardManager:
            manager.compute_score = score_multiturn
            output.reward_score = None
            output.extra_fields = {"last_assistant_response": "```python\nprint(0)\n```", "codecontests_tool_calls": 1}
            await worker._compute_score([output], kwargs=kwargs)
            assert output.reward_score == 0  # The decoded transcript would score 1.
            assert output.extra_fields["reward_extra_info"]["tool_calls"] == 1
        assert shared_info == {"index": 42}

    asyncio.run(drive())
    assert '"uid": "v1-diagnostic-uid"' in caplog.text
    assert '"session_id": "7"' in caplog.text
    assert '"evaluated": 1' in caplog.text
