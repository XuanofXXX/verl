# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf


@pytest.mark.skipif(not torch.cuda.is_available(), reason="measures CUDA allocations")
def test_v1_old_policy_restore_reuses_parameter_storage(monkeypatch):
    from megatron.core.distributed import DistributedDataParallel

    from verl.experimental.separation.engine_workers import DetachActorWorker
    from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainer, PPOTrainerSeparateAsync

    dense = torch.ones(16384, device="cuda")
    expert = torch.ones_like(dense)
    offloaded = torch.empty(0, device="cuda")
    offloaded.cpu_data = torch.ones(8)
    ddp = Mock(spec=DistributedDataParallel)
    ddp.buffers = [SimpleNamespace(param_data=dense), SimpleNamespace(param_data=offloaded)]
    ddp.expert_parallel_buffers = [SimpleNamespace(param_data=expert)]
    unwrapped = torch.nn.Linear(8, 8, bias=False, device="cuda")
    tensors = [dense, expert, offloaded.cpu_data, unwrapped.weight.detach()]
    pointers = [tensor.data_ptr() for tensor in tensors]

    worker = DetachActorWorker.__new__(DetachActorWorker)
    worker.config = OmegaConf.create({"actor": {"strategy": "megatron"}})
    worker._strategy_handlers = None
    worker.actor = SimpleNamespace(engine=SimpleNamespace(module=[ddp, unwrapped]))
    for tensor in tensors:
        tensor.fill_(1)
    worker.save_model_to_cpu(0)
    for tensor in tensors:
        tensor.fill_(2)

    trainer = PPOTrainerSeparateAsync.__new__(PPOTrainerSeparateAsync)
    trainer.actor_rollout_wg = worker
    trainer.config = OmegaConf.create({"algorithm": {}})
    trainer.local_trigger_step = 1

    def compute_with_old_weights(self, batch, metrics):
        assert all(tensor.flatten()[0].item() == 1 for tensor in tensors)
        return batch

    monkeypatch.setattr(PPOTrainer, "_compute_old_log_prob", compute_with_old_weights)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    batch = object()
    assert trainer._compute_old_log_prob(batch, {}) is batch
    torch.cuda.synchronize()
    assert torch.cuda.max_memory_allocated() == baseline
    assert [tensor.data_ptr() for tensor in tensors] == pointers
    assert all(torch.all(tensor == 2).item() for tensor in tensors)
