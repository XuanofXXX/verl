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

"""Validate diagnostics configuration and the launcher's explicit overrides."""

import os
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from verl.workers.config.engine import McoreEngineConfig


@pytest.mark.parametrize(
    "field,value",
    [
        ("parameter_metrics_interval", -1),
        ("parameter_metrics_interval", True),
        ("parameter_metrics_interval", 1.5),
        ("parameter_metrics_chunk_size", 0),
        ("parameter_metrics_chunk_size", True),
        ("parameter_metrics_include", "*"),
        ("parameter_metrics_include", None),
        ("parameter_metrics_include", [1]),
        ("gradient_metrics_include", "*"),
        ("gradient_metrics_include", [""]),
        ("update_metrics_include", None),
        ("update_metrics_include", [" "]),
        ("hidden_state_metrics_interval", -1),
        ("hidden_state_metrics_interval", True),
        ("hidden_state_metrics_interval", 1.5),
        ("hidden_state_metrics_include", "*.mlp"),
        ("hidden_state_metrics_include", [1]),
    ],
)
def test_invalid_parameter_metrics_config_is_rejected(field, value):
    with pytest.raises(ValueError, match=field):
        McoreEngineConfig(**{field: value})


def test_parameter_metrics_are_opt_in_outside_experiment_template():
    assert McoreEngineConfig().parameter_metrics_interval == 0
    assert McoreEngineConfig().hidden_state_metrics_interval == 0
    config = McoreEngineConfig(parameter_metrics_interval=1, parameter_metrics_include=OmegaConf.create(["*.mlp.*"]))
    assert list(config.parameter_metrics_include) == ["*.mlp.*"]
    with pytest.raises(ValueError, match="Megatron-FSDP"):
        McoreEngineConfig(parameter_metrics_interval=1, use_megatron_fsdp=True)


def test_independent_lists_accept_omegaconf_and_empty_lists_and_default_to_moe():
    defaults = McoreEngineConfig()
    for field in ("parameter_metrics_include", "gradient_metrics_include", "update_metrics_include"):
        assert getattr(defaults, field) == ["*.mlp", "*.mlp.*"]
    assert defaults.hidden_state_metrics_include == ["*.mlp"]
    config = McoreEngineConfig(
        parameter_metrics_include=OmegaConf.create(["*.mlp.router"]),
        gradient_metrics_include=OmegaConf.create(["*.mlp.experts.*"]),
        update_metrics_include=[],
        hidden_state_metrics_include=OmegaConf.create(["*.mlp"]),
    )
    assert list(config.parameter_metrics_include) == ["*.mlp.router"]
    assert list(config.gradient_metrics_include) == ["*.mlp.experts.*"]
    assert config.update_metrics_include == []
    config.gradient_metrics_include.append("other")
    assert "other" not in config.parameter_metrics_include


def test_hydra_accepts_independent_module_lists_and_empty_update_list():
    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[3]
    prefix = "actor_rollout_ref.actor.megatron."
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        config = compose(
            config_name="ppo_trainer",
            overrides=[
                "model_engine=megatron",
                prefix + 'parameter_metrics_include=["*.mlp.router"]',
                prefix + 'gradient_metrics_include=["*.mlp.router", "*.mlp.experts.*"]',
                prefix + "update_metrics_include=[]",
                prefix + 'hidden_state_metrics_include=["decoder.layers.20.mlp"]',
                prefix + "hidden_state_metrics_interval=3",
            ],
        )
    engine = config.actor_rollout_ref.actor.megatron
    assert list(engine.parameter_metrics_include) == ["*.mlp.router"]
    assert list(engine.gradient_metrics_include) == ["*.mlp.router", "*.mlp.experts.*"]
    assert list(engine.update_metrics_include) == []
    assert list(engine.hidden_state_metrics_include) == ["decoder.layers.20.mlp"]
    assert engine.hidden_state_metrics_interval == 3
    assert config.actor_rollout_ref.ref.megatron.hidden_state_metrics_interval == 0
    assert config.critic.megatron.hidden_state_metrics_interval == 0


@pytest.mark.parametrize("custom", [False, True])
def test_template_keeps_glob_overrides_in_one_argument(custom):
    root = Path(__file__).resolve().parents[3]
    source = (root / "scripts/hope/qwen3_30a3b_template.sh").read_text()
    # Run only the new assignments and their array entries; never execute the
    # template's setup, environment dump, network access or training command.
    prefixes = ("PARAMETER_METRICS_", "GRADIENT_METRICS_", "UPDATE_METRICS_", "HIDDEN_STATE_METRICS_")
    assignments = [line for line in source.splitlines() if line.startswith(prefixes)]
    entries = [
        line
        for line in source.splitlines()
        if any("actor_rollout_ref.actor.megatron." + prefix.lower() in line for prefix in prefixes)
    ]
    snippet = "\n".join(assignments + ["overrides=(", *entries, ")", 'printf "%s\\n" "${overrides[@]}"'])
    env = {key: value for key, value in os.environ.items() if not key.startswith(prefixes)}
    include = '["*.mlp.router", "*.mlp.experts.*"]' if custom else '["*.mlp", "*.mlp.*"]'
    gradient_include = '["*.mlp.router"]' if custom else '["*.mlp", "*.mlp.*"]'
    update_include = "[]" if custom else '["*.mlp", "*.mlp.*"]'
    hidden_include = '["decoder.layers.0.mlp", "decoder.layers.20.mlp"]' if custom else '["*.mlp"]'
    if custom:
        env.update(
            PARAMETER_METRICS_INTERVAL="1",
            PARAMETER_METRICS_INCLUDE=include,
            GRADIENT_METRICS_INCLUDE=gradient_include,
            UPDATE_METRICS_INCLUDE=update_include,
            HIDDEN_STATE_METRICS_INTERVAL="3",
            HIDDEN_STATE_METRICS_INCLUDE=hidden_include,
        )
    result = subprocess.run(["bash", "-c", snippet], env=env, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines() == [
        "actor_rollout_ref.actor.megatron.parameter_metrics_interval=1",
        f"actor_rollout_ref.actor.megatron.parameter_metrics_include={include}",
        f"actor_rollout_ref.actor.megatron.gradient_metrics_include={gradient_include}",
        f"actor_rollout_ref.actor.megatron.update_metrics_include={update_include}",
        f"actor_rollout_ref.actor.megatron.hidden_state_metrics_interval={3 if custom else 1}",
        f"actor_rollout_ref.actor.megatron.hidden_state_metrics_include={hidden_include}",
    ]
