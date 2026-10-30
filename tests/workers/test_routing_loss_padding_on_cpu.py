# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Routing signals without cached jagged lengths must match PPO responses."""

import pytest
import torch
from tensordict import TensorDict

from verl.workers.config import ActorConfig
from verl.workers.utils.losses import ppo_loss


@pytest.mark.parametrize("mode", ["rspo", "regret"])
@pytest.mark.parametrize("lengths", [[3, 5], [1421, 1200, 1100, 1000, 999, 1000, 1100, 1100]])
def test_routing_signals_use_response_padding(mode, lengths):
    batch_size = len(lengths)

    def nested(rows):
        return torch.nested.as_nested_tensor(rows, layout=torch.jagged)

    prompts = nested([torch.ones(2, dtype=torch.long) for _ in lengths])
    responses = nested([torch.ones(n, dtype=torch.long) for n in lengths])
    masks = [torch.ones(n) for n in lengths]
    masks[0][1] = 0  # Tool/observation token remains in the response layout.
    data = TensorDict(
        {
            "prompts": prompts,
            "responses": responses,
            "response_mask": nested(masks),
            "old_log_probs": nested([torch.zeros(n) for n in lengths]),
            "advantages": nested([torch.ones(n) for n in lengths]),
        },
        batch_size=[batch_size],
    )
    for key, value in {"dp_size": 1, "batch_num_tokens": None, "global_batch_size": None}.items():
        data.set_non_tensor(key, value)
    offsets = responses.offsets()

    def signal(value):
        # Deliberately omit max_seqlen, as the combined routing producer does.
        return torch.nested.nested_tensor_from_jagged(torch.full((sum(lengths),), value), offsets)

    output = {
        "log_probs": nested([torch.zeros(n + 2, requires_grad=True) for n in lengths]),
        "routing_shift_severity": signal(0.25),
    }
    if mode == "rspo":
        output.update(router_shift_weights=signal(0.8), router_shift_raw_ratio=signal(0.75))
    else:
        output["routing_regret_weights"] = signal(0.8)
    config = ActorConfig(strategy="megatron", rollout_n=1, ppo_micro_batch_size_per_gpu=1)
    loss, metrics = ppo_loss(config, output, data)
    assert loss.item() == pytest.approx(-0.8)
    assert metrics["shift_ir/mean_shift"].values == pytest.approx([0.25])
    loss.backward()
