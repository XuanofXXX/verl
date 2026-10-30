# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from tensordict import TensorDict

from verl.trainer.ppo.core_algos import get_policy_loss_fn
from verl.workers.config import ActorConfig
from verl.workers.config.actor import PolicyLossConfig
from verl.workers.utils.losses import ppo_loss


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("v1", [False, True])
def test_clip_only_loss_and_gradients(sign, v1):
    config = ActorConfig(
        strategy="megatron",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(loss_mode="clip_only"),
        clip_ratio_low=0.2,
        clip_ratio_high=0.28,
    )
    ratios = torch.tensor([[0.5, 1.0, 1.2, 1.5, 5.0, 1.1]])
    log_probs = ratios.log().requires_grad_()
    advantages = torch.full_like(ratios, sign)
    mask = torch.tensor([[1, 1, 1, 1, 1, 0]])
    weights = torch.full_like(ratios, 0.5)
    if v1:
        # Exercise V1's engine loss callback with packed model output,
        # response masking, rollout correction, dispatch and metric wrapping.
        def nested(row):
            return torch.nested.as_nested_tensor([row.flatten()], layout=torch.jagged)

        data = TensorDict(
            {
                "prompts": nested(torch.ones(2, dtype=torch.long)),
                "responses": nested(torch.ones(6, dtype=torch.long)),
                "response_mask": nested(mask),
                "old_log_probs": nested(torch.zeros_like(ratios)),
                "advantages": nested(advantages),
                "rollout_is_weights": nested(weights),
            },
            batch_size=[1],
        )
        for key, value in {"dp_size": 1, "batch_num_tokens": None, "global_batch_size": None}.items():
            data.set_non_tensor(key, value)
        packed = torch.cat([torch.zeros(1), log_probs.flatten(), torch.zeros(1)])
        loss, metrics = ppo_loss(config, {"log_probs": nested(packed)}, data)
        assert metrics["actor/pg_clipfrac"].values == pytest.approx([0.6])
    else:
        loss, metrics = get_policy_loss_fn("clip_only")(
            torch.zeros_like(ratios),
            log_probs,
            advantages,
            mask,
            config=config,
            rollout_is_weights=weights,
        )
        assert metrics["actor/pg_clipfrac"] == pytest.approx(0.6)
    assert loss.item() == pytest.approx(-sign * 0.5 * (0.8 + 1.0 + 1.2 + 1.28 + 1.28) / 5)
    loss.backward()
    torch.testing.assert_close(log_probs.grad, torch.tensor([[0, -sign * 0.1, -sign * 0.12, 0, 0, 0]]))
