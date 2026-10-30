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

"""GMPO loss and gradient invariance under micro-batching and DP averaging."""

import pytest
import torch

from verl.trainer.ppo.core_algos import compute_policy_loss_geo_mean
from verl.workers.config import ActorConfig


def _config(**global_batch_info):
    return ActorConfig(
        strategy="megatron",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        clip_ratio_low=0.4,
        clip_ratio_high=0.4,
        global_batch_info=global_batch_info,
    )


@pytest.mark.parametrize("dp_size", [1, 2, 4])
@pytest.mark.parametrize("partition", ["whole", "singletons", "uneven"])
@pytest.mark.parametrize("correction", ["none", "router", "router_and_rollout"])
def test_geo_mean_loss_and_gradient_invariant(dp_size, partition, correction):
    """Sum micro-batch gradients and average DP ranks, as the engine does."""
    generator = torch.Generator().manual_seed(7)
    lengths = torch.tensor([7, 4, 2, 6, 1, 3, 5, 0])
    mask = torch.arange(7)[None, :] < lengths[:, None]
    old = -torch.rand(8, 7, generator=generator, dtype=torch.float64)
    current = old + 1.4 * torch.rand(8, 7, generator=generator, dtype=torch.float64) - 0.7
    advantages = torch.tensor([1.0, -2.0, 0.5, -0.7, 1.2, -1.3, 0.0, 4.0])[:, None].expand_as(old)
    router_weights = 0.8 + 0.2 * torch.rand(8, 7, generator=generator, dtype=torch.float64)
    rollout_weights = 0.5 + torch.rand(8, 7, generator=generator, dtype=torch.float64)

    def loss(log_prob, indices, config):
        kwargs = {}
        if correction != "none":
            kwargs["router_shift_weights"] = router_weights[indices]
        if correction == "router_and_rollout":
            kwargs["rollout_is_weights"] = rollout_weights[indices]
        return compute_policy_loss_geo_mean(
            old[indices], log_prob[indices], advantages[indices], mask[indices], config=config, **kwargs
        )[0]

    whole_log_prob = current.clone().requires_grad_()
    whole = loss(whole_log_prob, torch.arange(8), _config())
    whole.backward()

    split_log_prob = current.clone().requires_grad_()
    config = _config(dp_size=dp_size, global_batch_size=8, batch_num_tokens=int(mask.sum()), loss_scale_factor=None)
    accumulated = torch.zeros((), dtype=torch.float64)
    for rank in range(dp_size):
        indices = torch.arange(rank, 8, dp_size)
        if partition == "singletons":
            chunks = indices.split(1)
        elif partition == "uneven":
            chunks = (indices[:1], indices[1:])
        else:
            chunks = (indices,)
        for chunk in chunks:
            micro_loss = loss(split_log_prob, chunk, config) / dp_size
            accumulated += micro_loss.detach()
            micro_loss.backward()

    torch.testing.assert_close(accumulated, whole.detach())
    torch.testing.assert_close(split_log_prob.grad, whole_log_prob.grad)
    assert torch.count_nonzero(split_log_prob.grad[~mask]) == 0


def test_geo_mean_default_remains_a_sequence_mean():
    """Sequence lengths must not turn GMPO into a token-weighted objective."""
    mask = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
    current = torch.zeros(3, 4, requires_grad=True)
    advantage = torch.tensor([1.0, -2.0, 1.5])
    loss, _ = compute_policy_loss_geo_mean(
        torch.zeros_like(current), current, advantage[:, None].expand_as(current), mask, config=_config()
    )
    loss.backward()
    torch.testing.assert_close(loss, -advantage.mean())
    expected_grad = -advantage[:, None] * mask / mask.sum(-1, keepdim=True) / 3
    torch.testing.assert_close(current.grad, expected_grad)


def test_geo_mean_dp_requires_global_sequence_count():
    """A token count alone cannot normalize GMPO's sequence-level objective."""
    values = torch.zeros(2, 3)
    with pytest.raises(ValueError, match="global_batch_size"):
        compute_policy_loss_geo_mean(
            values,
            values,
            torch.ones_like(values),
            torch.ones_like(values),
            config=_config(dp_size=2, batch_num_tokens=6),
        )
