# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""V1 rollout weights remain fixed until all requests for the evaluated step settle."""

from unittest.mock import MagicMock

import numpy as np
import pytest
from omegaconf import OmegaConf

from verl.trainer.ppo.v1 import trainer_base as base
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync


@pytest.mark.parametrize("last_step", [41, 42])
@pytest.mark.parametrize("precompute", [True, False])
@pytest.mark.parametrize("ready_after_first", [True, False])
def test_next_step_trains_while_previous_validation_runs(monkeypatch, precompute, ready_after_first, last_step):
    trainer = object.__new__(PPOTrainerSeparateAsync)
    trainer.overlap_validation = True
    trainer.trainer_mode = "separate_async"
    trainer.precompute_old_log_probs = precompute
    trainer.parameter_sync_step = 4
    trainer.steps_per_epoch = trainer.total_training_steps = last_step
    trainer.global_steps = 39
    trainer.config = OmegaConf.create(
        {
            "data": {"train_batch_size": 64},
            "trainer": {
                "project_name": "test",
                "experiment_name": "test",
                "logger": [],
                "val_before_train": False,
                "total_epochs": 1,
                "save_freq": 1,
                "test_freq": 10,
            },
            "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 8}, "temperature": 1}},
            "global_profiler": {"steps": None},
        }
    )
    trainer.val_dataloader = [{"raw_prompt": np.array(["q"], dtype=object)} for _ in range(2)]
    trainer.reward_loop_manager = MagicMock()
    events = []
    submitted = []
    manager = MagicMock()

    def generate(batch):
        if "validate" not in batch:
            assert batch["global_steps"] == 41
            assert min(batch["priority"]) > max(submitted)
            assert len(set(batch["priority"])) == 64
            events.append(("prefetch", trainer.global_steps))
            return
        assert batch["validate"] and batch["global_steps"] == 40
        assert events.count(("sync", 40)) == 1 and ("sync", 41) not in events
        submitted.extend(list(batch["priority"]))
        events.append(("submit", trainer.local_trigger_step))

    manager.generate_sequences.side_effect = generate
    trainer.replay_buffer = MagicMock()
    trainer.replay_buffer.get_sampleable_count.return_value = 48 if ready_after_first else 0

    def sample(*, global_steps, partition_id, batch_size):
        assert batch_size == 16 and partition_id == "train"
        events.append(("sample", global_steps, trainer.local_trigger_step))
        return base.KVBatchMeta(
            keys=[f"{global_steps}-{trainer.local_trigger_step}"], tags=[{}], partition_id="train"
        ), {}

    trainer.replay_buffer.sample.side_effect = sample

    def update(batch, *args):
        events.append(("update", trainer.global_steps, trainer.local_trigger_step))
        return batch

    trainer._update_local_batch = update
    trainer._balance_batch = trainer._compute_old_log_prob = lambda batch, metrics: batch

    def collect(step, sizes, counts):
        assert sizes == [1, 1] and list(counts.values()) == [8, 8]
        events.append(("collect", step))
        return {"val": step}

    trainer._collect_validation = collect
    trainer._validate = lambda: {"val": trainer.global_steps}  # final step remains synchronous
    trainer._save_checkpoint = lambda: events.append(("save", trainer.global_steps))
    trainer.on_step_end = lambda: events.append(("sync", trainer.global_steps))
    trainer._log_step_metrics = lambda metrics, step=None: events.append(
        ("metrics", step or trainer.global_steps, metrics.get("val"))
    )
    trainer._consume_sync_metrics = lambda: {}
    trainer.prepare_step = base.PPOTrainer.prepare_step.__get__(trainer)
    trainer._add_batch_to_generate = lambda: events.append(("normal", trainer.global_steps))
    trainer.train_dataloader = []
    trainer.train_dataloader_it = iter([{"raw_prompt": np.array(["q"] * 64, dtype=object)}])
    for name in (
        "on_step_begin",
        "on_train_begin",
        "on_sample_begin",
        "on_sample_end",
        "on_validate_begin",
        "on_validate_end",
        "_reissue_inflight_prompts",
        "_start_profiling",
        "_stop_profiling",
        "_shutdown_dump_executor",
        "_compute_metrics",
    ):
        setattr(trainer, name, MagicMock())
    for name in ("Tracking", "SkipManager", "kv_clear_storage_first"):
        monkeypatch.setattr(base, name, MagicMock())
    monkeypatch.setattr(base.tq, "kv_batch_put", MagicMock())
    trainer.fit(manager)

    assert submitted[1] == submitted[0] + 1 and submitted[0] > 1_000_000
    at = 0 if ready_after_first else 3
    assert events.count(("submit", at)) == 2
    assert events.index(("sample", 41, at)) < events.index(("submit", at)) < events.index(("update", 41, at))
    if not precompute and not ready_after_first:
        assert events.index(("update", 41, 0)) < events.index(("sample", 41, 3))
    assert events.index(("update", 41, 3)) < events.index(("collect", 40)) < events.index(("save", 41))
    assert events.index(("save", 41)) < events.index(("sync", 41))
    assert [ev for ev in events if ev[0] == "normal"] == [("normal", 40), ("normal", 41)]
    assert events.count(("prefetch", 41)) == int(last_step == 42)
    if last_step == 42:
        assert events.index(("update", 41, 3)) < events.index(("prefetch", 41)) < events.index(("collect", 40))
    assert not trainer._next_batch_prefetched
    assert ("metrics", 40, 40) in events and ("metrics", last_step, last_step) in events
    assert trainer._pending_validation is None and (last_step == 42 or trainer.timing_raw["testing_wait"] >= 0)


def test_reject_mixed_validation_weights_before_logging():
    trainer = object.__new__(PPOTrainerSeparateAsync)
    trainer.global_steps = 41
    trainer.replay_buffer = MagicMock()
    trainer.replay_buffer.sample.return_value = (
        base.KVBatchMeta(keys=["q_0_0"], tags=[{"min_global_steps": 40, "max_global_steps": 41}], partition_id="val"),
        {},
    )
    with pytest.raises(RuntimeError, match="Validation step 40: q_0_0 has max_global_steps=41"):
        trainer._collect_validation(40, [1], {})
