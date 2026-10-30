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

import math

import torch
from tensordict import TensorDict

from verl import DataProto
from verl.trainer.ppo.metric_utils import (
    RolloutMoELoadBalanceMetricsAccumulator,
    compute_moe_lb_metrics,
)


def _make_metrics_batch(routed_experts, response_mask):
    batch = TensorDict(
        {"routed_expert_load_counts": torch.nn.functional.one_hot(routed_experts, num_classes=4).sum(dim=(1, 3))},
        batch_size=[routed_experts.shape[0]],
    )
    return DataProto(batch=batch)


def test_actor_prefix_emits_max_min_mean_max_vio():
    # 2 layers, 4 experts. Layer 0 uniform, layer 1 skewed (expert 2 only).
    # routed_experts shape: [bsz, seqlen, layers, topk]
    routed = torch.tensor(
        [
            [
                [[0, 1], [2, 2]],
                [[0, 1], [2, 2]],
                [[0, 1], [2, 2]],
                [[0, 1], [2, 2]],
            ]
        ],
        dtype=torch.long,
    )
    response_mask = torch.tensor([[True, True, True, True]], dtype=torch.bool)

    acc = RolloutMoELoadBalanceMetricsAccumulator()

    batch = _make_metrics_batch(routed, response_mask)
    m = compute_moe_lb_metrics(
        metrics_batch=batch,
        moe_lb_metrics_interval=1,
        global_steps=1,
        accumulator=acc,
        prefix="actor/moe",
    )

    # Layer 0: 4 tokens * topk2 = 8 slots; experts 0,1 each get 4 -> f=[.5,.5,0,0],
    # dev=[1,1,-1,-1], max_vio=1, min_vio=-1.
    # Counts are reduced across layers into aggregate metrics.
    # Layer 1: all 8 slots to expert 2 -> f=[0,0,1,0], dev=[-1,-1,3,-1], max_vio=3.

    # max_vio = max over layers = 3.
    assert math.isclose(m["actor/moe/max_vio"], 3.0, abs_tol=1e-6)
    # mean_max_vio = mean over layers of per-layer max = (1 + 3)/2 = 2.0.
    assert math.isclose(m["actor/moe/mean_max_vio"], 2.0, abs_tol=1e-6)
    # Both layers have minimum violation -1.
    assert math.isclose(m["actor/moe/min_vio"], -1.0, abs_tol=1e-6)
    assert math.isclose(m["actor/moe/mean_min_vio"], -1.0, abs_tol=1e-6)
    assert math.isclose(m["actor/moe/cv"], (math.sqrt(4 / 3) + 2) / 2, abs_tol=1e-6)
    assert math.isclose(m["actor/moe/cv_max"], 2.0, abs_tol=1e-6)


def test_actor_interval_accumulates_and_emits():
    routed = torch.tensor(
        [
            [
                [[0, 1], [0, 1]],
                [[0, 1], [0, 1]],
            ]
        ],
        dtype=torch.long,
    )
    response_mask = torch.tensor([[True, True]], dtype=torch.bool)

    acc = RolloutMoELoadBalanceMetricsAccumulator()
    batch = _make_metrics_batch(routed, response_mask)

    # interval 2, step 1 -> accumulate but no emit.
    assert compute_moe_lb_metrics(batch, 2, 1, acc, "actor/moe") == {}
    # step 2 -> emit.
    m = compute_moe_lb_metrics(batch, 2, 2, acc, "actor/moe")
    assert "actor/moe/max_vio" in m


def test_actor_interval_zero_emits_nothing():
    acc = RolloutMoELoadBalanceMetricsAccumulator()
    batch = _make_metrics_batch(
        torch.zeros((1, 1, 1, 2), dtype=torch.long),
        torch.ones((1, 1), dtype=torch.bool),
    )
    assert compute_moe_lb_metrics(batch, 0, 1, acc, "actor/moe") == {}
