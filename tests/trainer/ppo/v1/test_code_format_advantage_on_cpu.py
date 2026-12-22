# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from verl.experimental.reward_loop import reward_loop
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage


def _worker(monkeypatch, penalty=0.1):
    config = OmegaConf.create(
        {
            "reward": {
                "reward_kwargs": {"think_format_penalty": penalty, "think_format_correct_only": True},
                "reward_model": {"enable": False},
            }
        }
    )

    def init(worker):
        worker.input_tokenizer = None
        worker.reward_manager = SimpleNamespace(run_single=AsyncMock())

    monkeypatch.setattr(reward_loop.RewardLoopWorker, "_init_reward_fn", init)
    monkeypatch.setattr(reward_loop, "valid_think_format", lambda tokenizer, item: item)
    return reward_loop.RewardLoopWorker(config)


def test_code_format_grpo_groups(monkeypatch):
    async def score():
        worker = _worker(monkeypatch)
        scores = []
        for acc, valid in [(0, False), (0, True), (1, False), (1, True)]:
            worker.reward_manager.run_single.return_value = {
                "reward_score": float(acc),
                "reward_extra_info": {"score": acc, "acc": acc},
            }
            result = await worker.compute_score([valid])
            info = result["reward_extra_info"]
            assert info["acc"] == info["score"] == acc
            assert info["think_format_valid"] == int(valid)
            assert info["think_format_reward"] == (-0.1 if acc and not valid else 0)
            scores.append(result["reward_score"])
        return scores

    scores = asyncio.run(score())
    assert scores == [0, 0, 0.9, 1]
    # All wrong, all correct, and mixed. Even unfiltered all-wrong groups must have zero advantage.
    rewards = torch.tensor(scores * 2).unsqueeze(1)
    adv, _ = compute_grpo_outcome_advantage(rewards, torch.ones_like(rewards), np.array([0, 0, 1, 1, 2, 2, 2, 2]))
    assert adv.sign().flatten().tolist() == [0, 0, -1, 1, -1, -1, 1, 1]


@pytest.mark.parametrize("info", [{}, {"acc": 0.5}])
def test_correct_only_requires_binary_acc(monkeypatch, info):
    async def score():
        worker = _worker(monkeypatch)
        worker.reward_manager.run_single.return_value = {"reward_score": 0, "reward_extra_info": info}
        await worker.compute_score([False])

    with pytest.raises(ValueError, match="binary acc"):
        asyncio.run(score())


def test_correct_only_preserves_correctness_priority(monkeypatch):
    with pytest.raises(ValueError, match="penalty < 1"):
        _worker(monkeypatch, penalty=1)
