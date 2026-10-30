# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Verify standalone PPO critic configs reach the actual V1 engine setup."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
from hydra import compose, initialize_config_dir

from verl.trainer.ppo.utils import need_critic
from verl.utils import omega_conf_to_dataclass
from verl.workers.config.critic import CriticConfig
from verl.workers.config.model import HFModelConfig


@pytest.mark.parametrize("name", ["ppo_qwen3_30a3b_trainer", "ppo_codecontests_checkers_multiturn_qwen35_gae"])
@pytest.mark.parametrize("tp", [1, 2])
def test_critic_config_reaches_v1_setup(tmp_path, monkeypatch, name, tp):
    root = Path(__file__).resolve().parents[4]
    model_path = str(tmp_path / "model")
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        config = compose(
            config_name=name,
            overrides=[
                f"actor_rollout_ref.model.path={model_path}",
                "actor_rollout_ref.actor.ppo_mini_batch_size=8",
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
                "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=6144",
                f"actor_rollout_ref.actor.megatron.tensor_model_parallel_size={tp}",
                "actor_rollout_ref.actor.megatron.context_parallel_size=8",
                "actor_rollout_ref.actor.megatron.expert_model_parallel_size=8",
                "actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1",
            ],
        )
    assert config.trainer.use_v1 and need_critic(config)
    assert config.algorithm.adv_estimator == "gae" and config.algorithm.gamma == config.algorithm.lam == 1
    # Prevent HF file/network loading; retain real Hydra/dataclass conversion and V1 setup statements.
    monkeypatch.setattr(HFModelConfig, "__post_init__", lambda self: None)
    path = root / "verl/trainer/ppo/v1/trainer_base.py"
    tree = ast.parse(path.read_text())
    trainer = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PPOTrainer")
    setup = next(node for node in trainer.body if isinstance(node, ast.FunctionDef) and node.name == "_setup")
    branch = next(
        node for node in setup.body if isinstance(node, ast.If) and ast.unparse(node.test) == "self.use_critic"
    )
    namespace = {
        "self": SimpleNamespace(config=config),
        "omega_conf_to_dataclass": omega_conf_to_dataclass,
        "CriticConfig": CriticConfig,
    }
    exec(compile(ast.Module(body=branch.body[:3], type_ignores=[]), str(path), "exec"), namespace)
    critic = namespace["critic_cfg"]
    assert critic.model.path == model_path and not critic.model.use_fused_kernels
    assert critic.ppo_mini_batch_size == 8 and critic.ppo_micro_batch_size_per_gpu == 1
    assert critic.engine.max_token_len_per_gpu == critic.engine.infer_max_token_len_per_gpu == 6144
    assert critic.engine.tensor_model_parallel_size == tp
    assert critic.engine.context_parallel_size == critic.engine.expert_model_parallel_size == 8
    assert critic.engine.expert_tensor_parallel_size == 1
    assert critic.engine.param_offload and critic.engine.optimizer_offload and critic.engine.use_mbridge
    assert not critic.engine.use_dist_checkpointing and critic.engine.dist_checkpointing_path is None
