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

import asyncio
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest
import torch
from omegaconf import OmegaConf

from verl import DataProto
from verl.experimental.fully_async_policy import fully_async_trainer
from verl.experimental.fully_async_policy.fully_async_rollouter import FullyAsyncRollouter
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.utils import Role


@pytest.mark.parametrize("step", [1, 2])
def test_recompute_old_policy_carries_router_reference_and_metrics(monkeypatch, step):
    trainer_cls = fully_async_trainer.FullyAsyncTrainer.__ray_metadata__.modified_class
    trainer = trainer_cls.__new__(trainer_cls)
    trainer.local_trigger_step = step
    trainer.actor_rollout_wg = Mock()
    trainer.metrics = {}
    trainer.timing_raw = {}
    trainer.config = OmegaConf.create(
        {
            "algorithm": {"rollout_correction": {"bypass_mode": False}},
            "actor_rollout_ref": {"actor": {"loss_agg_mode": "token-mean", "loss_scale_factor": None}},
        }
    )
    mask = torch.ones(1, 2)
    batch = DataProto.from_dict(tensors={"response_mask": mask})
    reference = DataProto.from_dict(
        tensors={
            "entropys": mask,
            "old_log_probs": -mask,
            "old_native_experts": mask.long(),
            "old_router_probs": mask / 2,
        }
    )
    metric = "numeric_router/margin_p1"
    monkeypatch.setattr(RayPPOTrainer, "_compute_old_log_prob", lambda self, batch: (reference, 0.25, {metric: 0.5}))

    result = trainer._fit_compute_log_prob(batch)

    torch.testing.assert_close(result.batch["old_log_probs"], -mask)
    torch.testing.assert_close(result.batch["old_native_experts"], mask.long())
    torch.testing.assert_close(result.batch["old_router_probs"], mask / 2)
    assert trainer.metrics[metric] == 0.5
    calls = [call.save_model_to_cpu(step)]
    if step != 1:
        calls.extend([call.restore_model_from_cpu(1), call.restore_model_from_cpu(step), call.clear_cpu_model(step)])
    assert trainer.actor_rollout_wg.method_calls == calls


def test_trainer_initializes_optimizer_steps_before_logging_and_creating_workers(monkeypatch):
    trainer_cls = fully_async_trainer.FullyAsyncTrainer.__ray_metadata__.modified_class
    tracking = Mock()
    worker_class = Mock()
    monkeypatch.setattr(fully_async_trainer, "Tracking", tracking)
    monkeypatch.setattr(fully_async_trainer, "RayClassWithInitArgs", worker_class)
    monkeypatch.setattr(trainer_cls, "_init_dump_executor", Mock())
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "hybrid_engine": False,
                "actor": {"optim": {"total_training_steps": -1}, "ppo_mini_batch_size": 8, "use_kl_loss": False},
                "model": {},
            },
            "algorithm": {"use_kl_in_reward": False, "adv_estimator": "grpo"},
            "critic": {"enable": False, "optim": {"total_training_steps": 100}},
            "reward": {"reward_model": {"enable": False}},
            "trainer": {
                "nnodes": 1,
                "n_gpus_per_node": 8,
                "device": "cpu",
                "project_name": "test",
                "experiment_name": "fully_async",
                "logger": ["console"],
            },
            "rollout": {"nnodes": 1, "n_gpus_per_node": 8},
            "async_training": {
                "trigger_parameter_sync_step": 4,
                "require_batches": 1,
                "use_trainer_do_validate": False,
            },
        }
    )
    OmegaConf.set_struct(config, True)
    resource_pools = SimpleNamespace(get_resource_pool=Mock(return_value="trainer"))
    trainer = trainer_cls(config, None, {Role.Actor: object()}, resource_pools, total_optimizer_steps=20)
    try:
        assert trainer.total_train_steps == 5
        assert trainer.config.actor_rollout_ref.actor.optim.total_training_steps == 20
        assert trainer.config.critic.optim.total_training_steps == 100
        logged_config = tracking.call_args.kwargs["config"]
        assert logged_config["actor_rollout_ref"]["actor"]["optim"]["total_training_steps"] == 20
        trainer.resource_pool_to_cls = defaultdict(dict)
        trainer._create_actor_rollout_classes()
        assert worker_class.call_args.kwargs["config"].actor.optim.total_training_steps == 20
    finally:
        trainer.progress_bar.close()


@pytest.mark.asyncio
async def test_rollouter_fit_propagates_generation_failure():
    cls = FullyAsyncRollouter.__ray_metadata__.modified_class
    rollouter = cls.__new__(cls)
    rollouter.message_queue_client = Mock()
    rollouter.lock = asyncio.Lock()
    rollouter._resume_event = asyncio.Event()
    rollouter._streaming_generation_main = AsyncMock(side_effect=RuntimeError("checker failed"))
    rollouter._async_monitor_loop = asyncio.Event().wait
    with pytest.raises(RuntimeError, match="checker failed"):
        await rollouter.fit()


@pytest.mark.asyncio
@pytest.mark.parametrize(("threshold", "queue_capacity", "sample_capacity"), [(-1, 161, 128), (0.25, 40, 40)])
async def test_staleness_backpressure_and_replica_capacity(threshold, queue_capacity, sample_capacity):
    rollouter_cls = FullyAsyncRollouter.__ray_metadata__.modified_class
    rollouter = rollouter_cls.__new__(rollouter_cls)
    rollouter.lock = asyncio.Lock()
    rollouter.config = OmegaConf.create({"async_training": {"trigger_parameter_sync_step": 4}})
    rollouter.staleness_threshold = threshold
    rollouter.required_samples = 8
    rollouter.total_rollout_steps = 160
    rollouter.concurrent_samples_per_replica = 16
    rollouter.max_required_samples = None
    rollouter.llm_server_manager = SimpleNamespace(get_active_server_count=Mock(return_value=8))
    rollouter._active_count_history = [(0, 0, 0)]
    rollouter.active_tasks = set()
    rollouter.paused = False
    rollouter.staleness_samples = 100
    rollouter.message_queue_client = SimpleNamespace(get_statistics=AsyncMock(return_value={"queue_size": 1}))

    assert rollouter.get_total_optimizer_steps() == 20
    await rollouter.set_max_required_samples()
    assert rollouter.max_queue_size == queue_capacity
    assert rollouter.max_concurrent_samples == sample_capacity
    assert await rollouter._should_pause_generation() == (threshold != -1)

    rollouter.llm_server_manager.get_replicas = Mock(return_value=[object()] * 4)
    rollouter._update_max_concurrent_samples()
    assert rollouter.max_concurrent_samples == min(64, sample_capacity)
