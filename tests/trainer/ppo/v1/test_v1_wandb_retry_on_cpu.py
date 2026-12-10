# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Run V1 fit through a completed step despite W&B Table upload failures."""

import json
import sys
from threading import Event
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from verl.utils.wandb_retry import wait_wandb


@pytest.mark.parametrize("recover", [True, False])
def test_v1_fit_advances_after_table_retries(monkeypatch, tmp_path, recover):
    from verl.trainer.ppo.v1 import trainer_base
    from verl.trainer.ppo.v1.replay_buffer import DAPO_FILTERED_REWARD_COUNTS_KEY

    monkeypatch.delenv("VERL_WANDB_MAX_ATTEMPTS", raising=False)
    monkeypatch.setenv("VERL_WANDB_RETRY_DELAY", "0")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    wandb, swanlab = MagicMock(), MagicMock()
    wandb.__version__ = "0.31.0"
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setitem(sys.modules, "swanlab", swanlab)
    table_attempts = []
    retry_started, release_retry = Event(), Event()

    def sleep(delay):
        retry_started.set()
        assert release_retry.wait(timeout=10)

    monkeypatch.setattr("verl.utils.wandb_retry.time.sleep", sleep)

    def log(data, step):
        if "training/filter_groups/filtered_reward_counts" in data:
            table_attempts.append(step)
            if not recover or len(table_attempts) < 2:
                raise RuntimeError("<!doctype html><title>403</title>403 Forbidden")

    wandb.log.side_effect = log
    monkeypatch.setattr(trainer_base.SkipManager, "init", MagicMock())
    monkeypatch.setattr(trainer_base.SkipManager, "set_step", MagicMock())
    monkeypatch.setattr(trainer_base, "kv_clear_storage_first", MagicMock())
    progress = MagicMock()
    monkeypatch.setattr(trainer_base, "tqdm", MagicMock(return_value=progress))
    trainer = MagicMock()
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "logger": ["wandb", "swanlab"],
                "project_name": "test",
                "experiment_name": "test",
                "val_before_train": False,
                "log_gpu_util": False,
                "total_epochs": 1,
                "save_freq": -1,
                "test_freq": -1,
            },
            "global_profiler": {"steps": None},
        }
    )
    trainer.global_steps = 0
    trainer.steps_per_epoch = trainer.total_training_steps = 1
    trainer._consume_sync_metrics.return_value = {}
    trainer._log_step_metrics = MethodType(trainer_base.PPOTrainer._log_step_metrics, trainer)

    def step(metrics, timing):
        metrics.update({"loss": 0.25, DAPO_FILTERED_REWARD_COUNTS_KEY: {0.0: 3}})
        return SimpleNamespace(keys=["sample"], partition_id="train")

    trainer.step.side_effect = step
    try:
        trainer_base.PPOTrainer.fit(trainer, MagicMock())
        assert retry_started.wait(timeout=5)
        # The actual V1 fit completed while the W&B retry was still waiting.
        assert trainer.global_steps == 2
        swanlab.log.assert_called_once_with(data={"loss": 0.25}, step=1)
    finally:
        release_retry.set()
        wait_wandb(timeout=10)
    progress.update.assert_called_once_with(1)
    swanlab.log.assert_called_once_with(data={"loss": 0.25}, step=1)
    wandb.Table.return_value.add_data.assert_called_once_with(1, "0:3")
    assert table_attempts == [1] * (2 if recover else 10)
    fallback = tmp_path / "verl-wandb-fallback.jsonl"
    assert fallback.exists() is not recover
    if not recover:
        assert json.loads(fallback.read_text())["data"]["rows"] == [[1, "0:3"]]
    trainer.logger.finish()
    wait_wandb(timeout=10)
