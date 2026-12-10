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

import os
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from verl.trainer.ppo.checkpoint_callback import CheckpointCallback
from verl.trainer.ppo.v1 import trainer_base
from verl.trainer.ppo.v1.trainer_base import PPOTrainer


class _StubTrainer(PPOTrainer):
    def on_step_end(self):
        pass

    def on_sample_end(self):
        pass


class _RecordingCallback(CheckpointCallback):
    def __init__(self, config=None, events=None):
        super().__init__(config=config)
        self.events = events if events is not None else []

    def on_save(self, trainer, global_step, checkpoint_dir, async_save=False, **kwargs):
        self.events.append(("on_save", global_step, checkpoint_dir, async_save))


def _make_trainer(tmp_path, events, async_save=False):
    trainer = _StubTrainer.__new__(_StubTrainer)
    trainer.trainer_mode = "sync"
    trainer.global_steps = 3
    trainer.use_critic = False
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "default_local_dir": str(tmp_path),
                "default_hdfs_dir": None,
                "resume_mode": "auto",
                "resume_from_path": None,
                "del_local_ckpt_after_load": False,
                "checkpoint_callback_class": None,
            },
            "actor_rollout_ref": {"actor": {"checkpoint": {"async_save": async_save}}},
        }
    )
    trainer.checkpoint_callback = _RecordingCallback(config=trainer.config, events=events)
    trainer.actor_rollout_wg = MagicMock()
    trainer.actor_rollout_wg.save_checkpoint.side_effect = lambda *a, **k: events.append(("wg_save",))
    dataloader = MagicMock()
    dataloader.state_dict.return_value = {}
    trainer.train_dataloader = dataloader
    return trainer


def test_save_fires_on_save_after_worker_save(tmp_path):
    events = []
    trainer = _make_trainer(tmp_path, events)

    trainer._save_checkpoint()

    expected_dir = os.path.join(str(tmp_path), "global_step_3")
    assert events == [
        ("wg_save",),
        ("on_save", 3, expected_dir, False),
    ]
    tracker = os.path.join(str(tmp_path), "latest_checkpointed_iteration.txt")
    with open(tracker) as f:
        assert f.read() == "3"


def test_async_save_fires_on_save_with_flag(tmp_path):
    events = []
    trainer = _make_trainer(tmp_path, events, async_save=True)

    trainer._save_checkpoint()

    expected_dir = os.path.join(str(tmp_path), "global_step_3")
    assert events[-1] == ("on_save", 3, expected_dir, True)
    assert not os.path.exists(os.path.join(str(tmp_path), "latest_checkpointed_iteration.txt"))


def test_on_save_not_fired_on_worker_failure(tmp_path):
    events = []
    trainer = _make_trainer(tmp_path, events)
    trainer.actor_rollout_wg.save_checkpoint.side_effect = RuntimeError("save failed")

    with pytest.raises(RuntimeError, match="save failed"):
        trainer._save_checkpoint()

    assert events == []


def test_callback_exception_propagates(tmp_path):
    events = []
    trainer = _make_trainer(tmp_path, events)
    trainer.checkpoint_callback.on_save = MagicMock(side_effect=RuntimeError("callback failed"))

    with pytest.raises(RuntimeError, match="callback failed"):
        trainer._save_checkpoint()


@pytest.mark.parametrize("prefetched", [False, True])
def test_resume_consumes_prefetched_batch_once(tmp_path, monkeypatch, prefetched):
    monkeypatch.setattr(trainer_base.tq, "save_checkpoint", lambda path, metadata: os.makedirs(path))
    monkeypatch.setattr(trainer_base.tq, "load_checkpoint", MagicMock())
    monkeypatch.setattr(trainer_base, "_count_tq_prompt_groups", lambda: 8 if prefetched else 4)
    trainer = _make_trainer(tmp_path, [])
    trainer.trainer_mode = "separate_async"
    trainer._next_batch_prefetched = prefetched
    trainer._save_checkpoint()

    resumed = _make_trainer(tmp_path, [])
    resumed.trainer_mode = "separate_async"
    resumed.config.trainer.resume_mode = "resume_path"
    resumed.config.trainer.resume_from_path = str(tmp_path / "global_step_3")
    resumed.config.data = {"train_batch_size": 4}
    resumed.config.skip = {"rollout_tq": {"enable": False}}
    resumed._load_checkpoint()
    resumed._add_prompts_to_generate = MagicMock()
    resumed._add_async_warmup_batches(1)
    resumed._add_prompts_to_generate.assert_not_called()
    resumed._add_batch_to_generate = MagicMock()
    resumed.prepare_step()
    assert resumed._add_batch_to_generate.call_count == int(not prefetched)
    resumed.prepare_step()
    assert resumed._add_batch_to_generate.call_count == 1 + int(not prefetched)
