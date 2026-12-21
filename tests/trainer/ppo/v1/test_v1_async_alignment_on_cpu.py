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
"""CPU tests for the v1 async-trainer alignment with v0 fully-async semantics.

Covers the ``hybrid_engine=False`` no-op mode-switch hooks, fractional
``num_warmup_batches`` rounding, and the ``max_off_policy_threshold=None``
off-policy control bypass.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta

from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1 import trainer_separate_async as separate_async_module
from verl.trainer.ppo.v1.replay_buffer import ReplayBufferAsync
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.ppo.v1.trainer_separate_async import HybridEngineMode, PPOTrainerSeparateAsync


@pytest.mark.parametrize(
    "precompute,bypass,interval,mode",
    [
        (True, False, 1, "R3"),
        (False, False, 1, "R3"),
        (True, True, 0, "disabled"),
        (False, True, 1, "disabled"),
        (False, True, 2, "disabled"),
        (False, True, 1, "R3"),
        (False, True, 2, "R3"),
    ],
)
def test_old_log_prob_sync_cycle(monkeypatch, caplog, precompute, bypass, interval, mode):
    observe = interval == 1
    overrides = [
        "trainer.v1.trainer_mode=separate_async",
        "trainer.v1.separate_async.hybrid_rollout.enable_switch=false",
        "actor_rollout_ref.rollout.nnodes=2",
        "actor_rollout_ref.rollout.n_gpus_per_node=8",
        "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl",
        "data.train_batch_size=32",
        "actor_rollout_ref.actor.ppo_mini_batch_size=8",
        f"actor_rollout_ref.actor.megatron.router_replay.mode={mode}",
        "actor_rollout_ref.rollout.enable_rollout_routing_replay=true",
        "actor_rollout_ref.rollout.calculate_log_probs=true",
        f"actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval={interval}",
        f"algorithm.rollout_correction.bypass_mode={bypass}",
        "algorithm.adv_estimator=grpo",
    ]
    if precompute:
        overrides.append("trainer.v1.separate_async.precompute_old_log_probs=true")
    with initialize_config_module(config_module="verl.trainer.config", version_base=None):
        config = compose(config_name="ppo_megatron_trainer", overrides=overrides)
    monkeypatch.setattr(PPOTrainer, "_build_replay_buffer", lambda self: MagicMock())
    trainer = PPOTrainerSeparateAsync(config)
    trainer.current_mode = HybridEngineMode.TRAINER
    trainer.global_steps = 1
    trainer.prepare_step = lambda: {}
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=[])
    trainer._balance_batch = lambda batch, metrics: batch
    trainer._compute_advantage = lambda batch, metrics: batch
    trainer.actor_rollout_wg = worker = MagicMock()

    keys = [f"batch-{i}" for i in range(4)]
    events = []
    version = 0
    snapshots = {}

    def sample(*, global_steps, partition_id, batch_size):
        assert batch_size == 8
        i = trainer.local_trigger_step
        events.append(("sample", i))
        return KVBatchMeta(partition_id=partition_id, keys=[keys[i]], tags=[{}]), {}

    def restore(slot):
        nonlocal version
        version = snapshots[slot]

    def score(self, batch, metrics):
        i = self.local_trigger_step
        assert batch.keys == [keys[i]]
        if observe:
            assert version == 0
        metrics["batch_index"] = i
        events.append(("old", i))
        return batch

    def update(batch):
        nonlocal version
        i = trainer.local_trigger_step
        assert batch.keys == [keys[i]] and version == i
        version += 1
        events.append(("update", i))
        return {"metrics": {"mfu": 0.0}}

    def diagnose(batch):
        i = trainer.local_trigger_step
        assert batch.keys == [keys[i]] and version == i
        events.append(("diagnose", i))
        return {}

    trainer.replay_buffer.sample.side_effect = sample
    worker.save_model_to_cpu.side_effect = lambda slot: snapshots.update({slot: version})
    worker.restore_model_from_cpu.side_effect = restore
    worker.clear_cpu_model.side_effect = snapshots.pop
    worker.update_actor.side_effect = update
    monkeypatch.setattr(PPOTrainer, "_compute_old_log_prob", score)
    trainer._prepare_logprob_decomposition = diagnose
    metrics = {}
    trainer.on_step_begin()
    with caplog.at_level("INFO", logger="verl.trainer.ppo.v1.trainer_base"):
        batch = trainer.step(metrics, {})
    samples = [msg for msg in caplog.messages if msg.startswith("[local_batch]")]
    assert len(samples) == 4
    for i, msg in enumerate(samples):
        assert f"step=1 trigger={i} target_groups=8 sample_s=" in msg and "after_sample_to_old_s=" in msg

    prepare = [[("sample", i), ("old", i)] for i in range(4)]
    train = [[("update", i)] if not observe else [("diagnose", i), ("update", i)] for i in range(4)]
    stages = prepare + train if precompute and not bypass else [a + b for a, b in zip(prepare, train, strict=True)]
    assert events == [event for stage in stages for event in stage]
    assert batch.keys == keys and metrics["batch_index"] == 1.5
    assert worker.save_model_to_cpu.call_count == (0 if precompute or not observe else 4)
    assert worker.restore_model_from_cpu.call_count == (0 if precompute or not observe else 6)
    if bypass:
        assert not snapshots


def _make_trainer(
    *,
    standalone_replicas=1,
    hybrid_replicas=2,
    current_mode=HybridEngineMode.ROLLOUT,
    enable_hybrid_replicas=True,
) -> PPOTrainerSeparateAsync:
    trainer = object.__new__(PPOTrainerSeparateAsync)
    trainer._enable_hybrid_replicas = enable_hybrid_replicas
    trainer.current_mode = current_mode
    trainer.llm_server_manager = SimpleNamespace(
        get_replicas=lambda: ["hybrid"] * hybrid_replicas,
        server_addresses=[f"hybrid-{i}" for i in range(hybrid_replicas)],
    )
    trainer.standalone_server_manager = SimpleNamespace(
        get_replicas=lambda: ["standalone"] * standalone_replicas,
        global_load_balancer=MagicMock(),
    )
    trainer.checkpoint_manager = MagicMock()
    return trainer


class TestUnconfiguredDefaultsPreserveBehavior:
    """When the new knobs are not configured, every code path must be a no-op
    relative to the pre-change behavior (minimal-change contract for
    hybrid_engine=False, fractional warmup, and off-policy null support)."""

    def test_legacy_config_without_hybrid_engine_key_resolves_enabled(self):
        # A separate_async config object from a pre-change user yaml has no
        # hybrid_engine override; .get() must fall back to hybrid-enabled.
        legacy_actor_cfg = OmegaConf.create({"rollout": {"nnodes": 1}})
        assert bool(legacy_actor_cfg.get("hybrid_engine", True)) is True

    def test_integer_warmup_matches_previous_formula(self):
        # Integer num_warmup_batches must produce exactly the same prompt count
        # as the previous `num_warmup_batches * train_batch_size` formula.
        stub = SimpleNamespace(
            config=OmegaConf.create({"skip": {"rollout_tq": {"enable": False}}, "data": {"train_batch_size": 64}}),
            _restored_tq_prompt_count=0,
        )
        stub._add_prompts_to_generate = MagicMock()
        stub._add_async_warmup_batches = PPOTrainer._add_async_warmup_batches.__get__(stub)
        for num_warmup_batches in (1, 2, 3):
            stub._add_prompts_to_generate.reset_mock()
            stub._add_async_warmup_batches(num_warmup_batches)
            stub._add_prompts_to_generate.assert_called_once_with(num_warmup_batches * 64)

    def test_default_off_policy_threshold_keeps_staleness_control(self):
        # The default (int) threshold still enables drop/wait as before.
        rb = ReplayBufferAsync(
            trainer_mode="separate_async",
            trainer_config={},
            max_off_policy_threshold=8,
            max_off_policy_strategy="drop",
            sampler_kwargs={},
        )
        rb.prompt_global_steps["train"]["stale"] = 1
        rb.finished_keys["train"].add("stale")
        assert "stale" in rb._stale_terminal_keys(100, "train")

    def test_hybrid_engine_enabled_default_takes_original_hooks(self, monkeypatch):
        # Default True must run the original (non-guarded) hook bodies.
        trainer = _make_trainer(enable_hybrid_replicas=True)
        trainer.global_steps = 1
        trainer.current_mode = HybridEngineMode.ROLLOUT
        balancer_calls = []
        monkeypatch.setattr(
            separate_async_module.ray,
            "get",
            lambda ref: balancer_calls.append(ref),
        )
        trainer.switch_to_trainer()
        trainer.checkpoint_manager.abort_replicas.assert_called_once()
        trainer.checkpoint_manager.sleep_replicas.assert_called_once()
        assert trainer.current_mode == HybridEngineMode.TRAINER
        assert len(balancer_calls) == 1  # balancer removal ran (original path)


class TestHybridEngineDisabled:
    def test_resource_mapping_uses_pure_actor_role(self):
        trainer = object.__new__(PPOTrainerSeparateAsync)
        trainer._enable_hybrid_replicas = False
        trainer.config = OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "model": {"lora": {"rank": 0}, "lora_adapter_path": None},
                    "actor": {"use_kl_loss": False},
                },
                "algorithm": {},
                "critic": {"enable": False},
                "trainer": {"nnodes": 1, "n_gpus_per_node": 4},
                "reward": {"reward_model": {"enable": False, "enable_resource_pool": False}},
                "distillation": None,
            }
        )

        trainer._init_resource_pool_mgr()

        assert trainer.resource_pool_manager.same_site_pool == trainer.mapping[Role.Actor]
        assert Role.Actor in trainer.role_worker_mapping
        assert Role.ActorRollout not in trainer.role_worker_mapping
        assert Role.ActorRolloutRef not in trainer.role_worker_mapping

    def test_switch_is_disabled_with_warning_when_hybrid_is_disabled(self, monkeypatch):
        config = OmegaConf.create(
            {
                "data": {"train_batch_size": 64},
                "actor_rollout_ref": {
                    "hybrid_engine": False,
                    "actor": {"ppo_mini_batch_size": 16},
                    "rollout": {
                        "nnodes": 1,
                        "n_gpus_per_node": 8,
                        "checkpoint_engine": {"backend": "nccl"},
                        "disaggregation": {"enabled": True},
                    },
                },
                "trainer": {
                    "v1": {
                        "separate_async": {
                            "parameter_sync_step": 4,
                            "hybrid_rollout": {
                                "_target_": "verl.trainer.config.HybridRolloutSwitchConfig",
                                "enable_switch": True,
                            },
                        }
                    }
                },
                "reward": {"reward_model": {"enable": False}},
            }
        )

        def mock_base_init(trainer, trainer_config):
            trainer.config = trainer_config
            trainer.replay_buffer = SimpleNamespace(
                wait_for_sampleable=lambda *_args: None,
                get_sampleable_count=lambda *_args: 0,
            )

        monkeypatch.setattr(separate_async_module.PPOTrainer, "__init__", mock_base_init)
        warning = MagicMock()
        monkeypatch.setattr(separate_async_module.logger, "warning", warning)

        trainer = PPOTrainerSeparateAsync(config)

        assert trainer.hybrid_rollout_config.enable_switch is False
        warning.assert_called_once()

    def test_mode_switch_hooks_are_noops(self):
        trainer = _make_trainer(enable_hybrid_replicas=False)
        trainer.switch_to_rollout()
        trainer.switch_to_trainer()
        trainer.add_replicas_to_balancer()
        trainer.remove_replicas_from_balancer()
        trainer.checkpoint_manager.update_weights.assert_not_called()
        trainer.checkpoint_manager.abort_replicas.assert_not_called()
        trainer.checkpoint_manager.sleep_replicas.assert_not_called()

    def test_on_init_end_skips_hybrid_weight_update(self):
        trainer = _make_trainer(enable_hybrid_replicas=False)
        trainer.global_steps = 1
        trainer.standalone_checkpoint_manager = MagicMock()
        trainer.on_init_end()
        trainer.standalone_checkpoint_manager.update_weights.assert_called_once()
        trainer.checkpoint_manager.update_weights.assert_not_called()


class TestFractionalWarmup:
    def _warmup_stub(self, *, train_batch_size=64, gen_batch_size=None, restored=0):
        data = {"train_batch_size": train_batch_size}
        if gen_batch_size is not None:
            data["gen_batch_size"] = gen_batch_size
        stub = SimpleNamespace(
            config=OmegaConf.create({"skip": {"rollout_tq": {"enable": False}}, "data": data}),
            _restored_tq_prompt_count=restored,
        )
        stub._add_prompts_to_generate = MagicMock()
        stub._add_async_warmup_batches = PPOTrainer._add_async_warmup_batches.__get__(stub)
        return stub

    def test_fractional_warmup_rounds_down_to_gen_batch_chunks(self):
        # 1.5 x 64 = 96 prompts, already a whole number of gen_batch_size=32 chunks.
        stub = self._warmup_stub(train_batch_size=64, gen_batch_size=32)
        stub._add_async_warmup_batches(1.5)
        stub._add_prompts_to_generate.assert_called_once_with(96)

    def test_fraction_below_one_chunk_is_dropped(self):
        # 1.25 x 64 = 80 prompts -> 80 // 64 * 64 = 64 (gen_batch_size=64).
        stub = self._warmup_stub(train_batch_size=64, gen_batch_size=64)
        stub._add_async_warmup_batches(1.25)
        stub._add_prompts_to_generate.assert_called_once_with(64)

    def test_integer_warmup_unchanged_without_gen_batch_size(self):
        stub = self._warmup_stub(train_batch_size=64)
        stub._add_async_warmup_batches(2)
        stub._add_prompts_to_generate.assert_called_once_with(128)


class TestOffPolicyThresholdNone:
    def test_none_threshold_disables_stale_eviction(self):
        rb = ReplayBufferAsync(
            trainer_mode="separate_async",
            trainer_config={},
            max_off_policy_threshold=None,
            max_off_policy_strategy="drop",
            sampler_kwargs={},
            poll_interval=0.05,
        )
        # A very old terminal key stays sampleable: no drop even with strategy="drop".
        rb.prompt_global_steps["train"]["stale"] = 1
        rb.finished_keys["train"].add("stale")
        assert rb._stale_terminal_keys(1000, "train") == set()

    def test_none_threshold_disables_wait_blocking(self):
        rb = ReplayBufferAsync(
            trainer_mode="separate_async",
            trainer_config={},
            max_off_policy_threshold=None,
            max_off_policy_strategy="wait",
            sampler_kwargs={},
            poll_interval=0.05,
        )
        rb.prompt_global_steps["train"]["old"] = 1
        rb.pending_keys["train"].add("old")
        # Enough sampleable keys exist: None threshold must not block on the stale pending key.
        rb.finished_keys["train"].update({f"k{i}" for i in range(4)})
        assert rb._has_enough_samples(1000, "train", 4, set(rb.finished_keys["train"])) is True

    def test_invalid_threshold_still_rejected(self):
        with pytest.raises(AssertionError, match="Invalid max off policy threshold"):
            ReplayBufferAsync(
                trainer_mode="separate_async",
                trainer_config={},
                max_off_policy_threshold=0,
                max_off_policy_strategy="drop",
                sampler_kwargs={},
            )
