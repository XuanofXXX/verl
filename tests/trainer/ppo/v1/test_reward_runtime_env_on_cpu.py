# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Pass configured reward resources through the real V1 launch path without Ray workers."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


@pytest.mark.parametrize("override_path", [False, True])
def test_v1_launch_forwards_reward_runtime_environment(monkeypatch, tmp_path, override_path):
    from verl.trainer import main_ppo

    root = Path(__file__).resolve().parents[4]
    runtime = yaml.safe_load((root / "verl/trainer/runtime_env.yaml").read_text())
    expected = runtime["env_vars"]["NLTK_DATA"]
    if override_path:
        expected = str(tmp_path / "nltk_data")
        runtime["env_vars"]["NLTK_DATA"] = expected
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_trainer", overrides=["transfer_queue.enable=true"])
    assert config.trainer.use_v1
    OmegaConf.update(config, "ray_kwargs.ray_init.runtime_env", runtime, force_add=True)
    calls = {}

    def run_remote(config):
        calls["v1"] = config.trainer.use_v1
        return "v1-result"

    class Runner:
        @staticmethod
        def remote():
            return SimpleNamespace(run=SimpleNamespace(remote=run_remote))

    monkeypatch.delenv("VERL_MAIN_DEBUGPY", raising=False)
    monkeypatch.setattr(main_ppo, "TaskRunnerV1", Runner)
    monkeypatch.setattr(main_ppo, "auto_set_device", lambda config: None)
    monkeypatch.setattr(main_ppo, "validate_config", lambda **kwargs: None)
    monkeypatch.setattr(main_ppo.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(main_ppo.ray, "init", lambda **kwargs: calls.update(init=kwargs))
    monkeypatch.setattr(main_ppo.ray, "get", lambda result: calls.update(result=result))
    main_ppo.main.__wrapped__(config)
    assert calls["v1"] and calls["result"] == "v1-result"
    actual = calls["init"]["runtime_env"]
    assert actual["env_vars"]["NLTK_DATA"] == expected
    assert actual["env_vars"]["TRANSFER_QUEUE_ENABLE"] == "1"
    assert "/.cache/" in actual["excludes"]
    assert "/benchmark/harbor_me2b/runs/" in actual["excludes"]


@pytest.mark.parametrize("math_run", [False, True])
def test_reward_worker_env_is_scoped_to_actor(monkeypatch, math_run):
    from verl.experimental.reward_loop import reward_loop

    root = Path(__file__).resolve().parents[4]
    flag = "VERL_SKIP_RUNTIME_CACHE_ISOLATION"
    overrides = [f"++reward.worker_env_vars.{flag}='1'"] if math_run else []
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_megatron_trainer", overrides=[*overrides, "reward.num_workers=1"])
    actor = Mock()
    node = {"Alive": True, "NodeID": "01" * 28, "Resources": {"CPU": 1}}
    ray = SimpleNamespace(remote=lambda cls: actor, nodes=lambda: [node], util=reward_loop.ray.util)
    monkeypatch.setattr(reward_loop, "ray", ray)
    reward_loop.RewardLoopManager(config)

    expected = {"env_vars": {flag: "1"}} if math_run else None
    assert actor.options.call_args.kwargs["runtime_env"] == expected
    assert flag not in OmegaConf.select(config, "ray_kwargs.ray_init.runtime_env.env_vars", default={})
