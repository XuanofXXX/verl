"""Check fixed TMax configs and the critic configuration consumed by V1."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from hydra import compose, initialize_config_dir

from verl.trainer.ppo.utils import need_critic
from verl.utils import omega_conf_to_dataclass
from verl.workers.config.critic import CriticConfig
from verl.workers.config.model import HFModelConfig


@pytest.mark.parametrize("estimator,tp", [("gae", 2), ("grpo", 1)])
def test_fixed_critic_config_reaches_v1(tmp_path, monkeypatch, estimator, tp):
    repo = Path(__file__).resolve().parents[3]
    source = tmp_path / "source"
    source.mkdir()
    agent_path = source / "agent_loop.yaml"
    agent_path.write_text(yaml.safe_dump([{"name": "tmax", "sandbox": {}}]))
    (source / "runtime_env.yaml").write_text("env_vars: {}\n")
    (source / "trainer.yaml").write_text(
        yaml.safe_dump(
            {
                "defaults": ["ppo_tmax_me2b", "_self_"],
                "hydra": {"searchpath": [f"file://{repo}/verl/trainer/config"]},
            }
        )
    )
    # Use a different path to ensure the config follows the launcher's MODEL_PATH.
    model_path = str(tmp_path / "Qwen3.5-35B-A3B")
    with initialize_config_dir(config_dir=str(source), version_base=None):
        config = compose(
            config_name="trainer",
            overrides=[
                f"algorithm.adv_estimator={estimator}",
                f"actor_rollout_ref.rollout.agent.agent_loop_config_path={agent_path}",
                "tmax.sandbox.command_timeout=240",
                f"tmax.sandbox.log_dir={tmp_path}/experiment",
                f"trainer.default_local_dir={tmp_path}/experiment/checkpoint",
                f"actor_rollout_ref.model.path={model_path}",
                "actor_rollout_ref.actor.ppo_mini_batch_size=8",
                "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
                "actor_rollout_ref.actor.use_dynamic_bsz=true",
                "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=6144",
                f"actor_rollout_ref.actor.megatron.tensor_model_parallel_size={tp}",
                "actor_rollout_ref.actor.megatron.context_parallel_size=8",
                "actor_rollout_ref.actor.megatron.expert_model_parallel_size=8",
                "actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1",
            ],
        )
    assert config.trainer.use_v1
    assert need_critic(config) == (estimator == "gae")
    assert config.actor_rollout_ref.rollout.agent.agent_loop_config_path == str(agent_path)

    assert config.tmax.sandbox.command_timeout == 240
    assert Path(config.tmax.sandbox.log_dir).resolve() == tmp_path / "experiment"

    # Execute V1's actual critic config preparation, stopping before Ray workers.
    # Only HF loading is stubbed; Hydra and critic/engine dataclasses are real.
    monkeypatch.setattr(HFModelConfig, "__post_init__", lambda self: None)
    path = repo / "verl/trainer/ppo/v1/trainer_base.py"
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
    assert critic.model.path == model_path
    assert not critic.model.use_fused_kernels
    assert critic.ppo_mini_batch_size == 8 and critic.ppo_micro_batch_size_per_gpu == 1
    assert critic.engine.max_token_len_per_gpu == critic.engine.infer_max_token_len_per_gpu == 6144
    assert critic.engine.tensor_model_parallel_size == tp
    assert critic.engine.context_parallel_size == critic.engine.expert_model_parallel_size == 8
    assert critic.engine.expert_tensor_parallel_size == 1
    assert critic.engine.param_offload and critic.engine.optimizer_offload and critic.engine.use_mbridge
    assert not critic.engine.use_dist_checkpointing and critic.engine.dist_checkpointing_path is None
