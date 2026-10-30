# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Compose local tool-training configs and exercise the actual V1 entrypoint dispatch."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from verl.trainer.ppo.utils import need_critic


@pytest.mark.parametrize(
    "name,tool_format",
    [
        ("ppo_codecontests_checkers_multiturn", "hermes"),
        ("ppo_codecontests_checkers_multiturn_qwen35", "qwen3_coder"),
    ],
)
def test_checker_training_config_dispatches_v1(monkeypatch, name, tool_format):
    from verl.trainer import main_ppo

    root = Path(__file__).resolve().parents[4]
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        config = compose(config_name=name)
    assert config.trainer.use_v1 and not need_critic(config)
    assert config.actor_rollout_ref.rollout.multi_turn.format == tool_format
    assert config.actor_rollout_ref.rollout.agent.default_agent_loop == "codecontests_tool_agent"
    assert config.reward.custom_reward_function.path.endswith("/examples/codecontests/multiturn_reward.py")
    assert config.data.train_files.endswith("/data/codecontests_checkers_multiturn/train.parquet")
    assert config.data.val_files.endswith("/data/codecontests_checkers_multiturn/valid.parquet")
    calls = []
    monkeypatch.delenv("VERL_MAIN_DEBUGPY", raising=False)
    monkeypatch.setattr(main_ppo, "auto_set_device", lambda config: None)
    monkeypatch.setattr(main_ppo, "validate_config", lambda **kwargs: None)
    monkeypatch.setattr(main_ppo, "run_ppo", lambda config, task_runner_class: calls.append(task_runner_class))
    main_ppo.main.__wrapped__(config)
    assert calls == [main_ppo.TaskRunnerV1]
