# Copyright 2026 Individual Contributor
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

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.logprob_decomposition import (
    aggregate_logprob_decomposition_metrics,
    preupdate_logprob_metrics,
)
from verl.trainer.ppo.v1 import trainer_base
from verl.trainer.ppo.v1.advantage_staleness import collect_sessions, summarize_sessions
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.ppo.v1.utils import MetricsAggregator


def nested(rows):
    return torch.nested.as_nested_tensor([torch.tensor(x, dtype=torch.float32) for x in rows], layout=torch.jagged)


def test_sessions_masks_and_buckets():
    batch = {
        "response_mask": torch.tensor([[1, 0], [1, 1], [1, 0], [1, 1], [0, 0]]),
        "advantages": torch.tensor([[1, 0], [1, 1], [-1, 0], [99, 99], [0, 0]]),
        "old_log_probs": torch.tensor([[1, 99], [2, 3], [-4, 99], [99, 99], [0, 0]]),
        "rollout_log_probs": torch.zeros(5, 2),
    }
    tags = [{"max_global_steps": i} for i in (1, 3, 3, 2, 2)]
    tags[3]["is_padding"] = True
    rows = collect_sessions(batch, ["u_a_0_0", "u_a_0_1", "u_a_1_0", "pad_0_0", "empty_0_0"], tags, 8)
    assert len(rows) == 2 and rows[0]["h"] == 2
    out = summarize_sessions(rows, 2)
    assert out["adv_staleness/lag/ge5/mean_pg"] == 3
    assert out["adv_staleness/token/mean_ah"] == 2.5
    assert out["adv_staleness/token/common_h"] == -0.5
    assert out["adv_staleness/token/centered_ah"] == 3
    assert out["adv_staleness/negative/mean_h"] == -4
    expected = (torch.arange(1.0, 4.0).expm1().mean() - torch.tensor(-4.0).expm1()) / 2
    assert out["adv_staleness/active/mean_ratio_pg"] == pytest.approx(expected.item())
    assert summarize_sessions(rows[:1], 2)["adv_staleness/active/groups"] == 0
    for r in rows:
        r["a"] = 0
    assert "adv_staleness/active/mean_pg" not in summarize_sessions(rows, 2)


@pytest.mark.parametrize("bypass", [True, False])
def test_v1_cycle(monkeypatch, bypass):
    config = OmegaConf.create(
        dict(
            data=dict(train_batch_size=2),
            actor_rollout_ref=dict(rollout=dict(n=2)),
            algorithm=dict(adv_estimator="grpo", gamma=1.0, lam=1.0, use_kl_in_reward=False, rollout_correction=None),
        )
    )
    if bypass:
        config.algorithm.rollout_correction = dict(bypass_mode=True)
    trainer = SimpleNamespace(
        config=config, global_steps=7, parameter_sync_step=2, prepare_step=lambda: {}, precompute_old_log_probs=True
    )

    def prepare(i, *args):
        keys = [f"group_{i}_{j}_0" for j in range(2)]
        batch = KVBatchMeta(partition_id="train", keys=keys, tags=[{"max_global_steps": 6 - i * 3} for _ in keys])
        return batch, {"r3_logprob/direction/positive/mean_update": float(i)}

    def get(keys, **kwargs):
        uid = keys[0].rsplit("_", 2)[0]
        scale = 1 if uid == "group_0" else -2
        return TensorDict(
            dict(
                uid=[uid, uid],
                rm_scores=nested([[1], [0, 0]]),
                response_mask=nested([[1], [1, 1]]),
                old_log_probs=nested([[scale], [0, 0]]),
                rollout_log_probs=nested([[0], [0, 0]]),
            ),
            batch_size=[2],
        )

    writes = []

    def put(fields, **kwargs):
        writes.append(fields)
        return KVBatchMeta(**kwargs, tags=[{} for _ in kwargs["keys"]])

    trainer._prepare_local_batch = prepare
    trainer._update_local_batch = lambda batch, metrics, timing: PPOTrainer._compute_advantage(trainer, batch, metrics)
    monkeypatch.setattr(trainer_base.tq, "kv_batch_get", get)
    monkeypatch.setattr(trainer_base.tq, "kv_batch_put", put)
    metrics = {}
    PPOTrainer.step(trainer, metrics, {})
    assert len(writes) == 2 and all(set(x.keys()) == {"advantages", "returns"} for x in writes)
    assert "_drift_sessions" not in metrics
    assert metrics["adv_staleness/local_step/1/direction/positive/mean_update"] == 1.0
    if bypass:
        assert "adv_staleness/active/groups" not in metrics
    else:
        assert metrics["adv_staleness/active/groups"] == 2
        assert metrics["adv_staleness/active/positive_fraction"] == 0.5
        assert metrics["adv_staleness/active/p90"] == pytest.approx(0.175 / (0.5**0.5 + 1e-6))
        assert metrics["adv_staleness/lag/2_to_lt5/groups"] == 1


def test_direction_uses_actual_old_and_pools_across_shards():
    data = TensorDict(
        dict(
            response_mask=nested([[1, 0], [1], [1]]),
            advantages=nested([[1, 0], [-1], [1]]),
            old_log_probs=nested([[1, 0], [2], [2]]),
            r3_old_replay_log_probs=nested([[-2, 0], [-1], [2]]),
            rollout_log_probs=nested([[0, 0], [0], [0]]),
            r3_sampled=torch.tensor([False] * 3),
            r3_real=torch.tensor([True, True, False]),
        ),
        batch_size=[3],
    )
    scores = nested([[3, 99, 0], [1, 0], [0, 0]])
    result = preupdate_logprob_metrics(data, None, scores, diagnostic_replay=data["r3_old_replay_log_probs"])
    pooled = aggregate_logprob_decomposition_metrics({k: [v, v] for k, v in result.items()})
    assert pooled["r3_logprob/direction/positive/mean_update"] == 2
    agg = MetricsAggregator()
    for _ in range(2):
        agg.add_step_metrics(pooled)
    out = agg.get_aggregated_metrics()
    assert out["r3_logprob/direction/negative/rows"] == 4
    assert out["r3_logprob/direction/negative/mean_update"] == 1
    assert out["r3_logprob/direction/positive/aligned_fraction"] == 1
