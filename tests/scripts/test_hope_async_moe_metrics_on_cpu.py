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

"""Run experiment scripts against a capture-only template, without Ray or GPUs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ["math/qwen35_grpo_math.sh", "code_contests/qwen35/grpo_no_kl_qwen35_cc.sh"]
METRIC_FIELDS = (
    "parameter_metrics_interval",
    "parameter_metrics_include",
    "gradient_metrics_include",
    "update_metrics_include",
    "hidden_state_metrics_interval",
    "hidden_state_metrics_include",
)
CAPTURE_FIELDS = (
    *(field.upper() for field in METRIC_FIELDS),
    "VERL_DIR",
    "VERL_CONFIG_NAME",
    "TRAIN_DATA_PATH",
    "TEST_DATA_PATH",
    "CODECONTESTS_TESTLIB",
    "TRAINER_MODE",
    "ACTOR_NNODES",
    "ROLLOUT_NNODES",
    "ACTOR_TP",
    "ACTOR_PP",
    "ACTOR_CP",
    "ACTOR_EP",
    "ROLLOUT_TP",
    "TRAIN_BATCH_SIZE",
    "PPO_MINI_BATCH_SIZE",
    "PPO_MAX_TOKEN_LEN_PER_GPU",
    "USE_KL_LOSS",
    "USE_KL_IN_REWARD",
    "KL_COEF",
    "KL_LOSS_COEF",
    "CUSTOM_REWARD_FUNCTION_PATH",
    "ROUTING_REPLAY_MODE",
    "ENABLE_ROUTING_DRIFT_METRIC",
    "ENABLE_ROLLOUT_ROUTING_REPLAY",
)


def _run_experiment(tmp_path, experiment, overrides=None, args=()):
    if not (ROOT / "scripts/hope" / experiment).is_file():
        pytest.skip("Legacy experiment launcher is local-only")
    checkout = tmp_path / "checkout"
    template = checkout / "scripts/hope/qwen3_30a3b_template.sh"
    template.parent.mkdir(parents=True)
    # Execute only the template's resource configuration block, excluding cluster
    # bootstrap and environment dumps; capture an explicit environment allowlist.
    shared = (ROOT / "scripts/hope/qwen3_30a3b_template.sh").read_text()
    start = shared.index("# ----- separate async resource allocation")
    end = shared.index("# ----- performance collection", start)
    resource_setup = (
        "EXTRA=()\nppo_mini_batch_size=$PPO_MINI_BATCH_SIZE\n"
        "train_batch_size=$TRAIN_BATCH_SIZE\nrollout_n=$ROLLOUT_N\n"
        + shared[start:end]
        + '\nset -- "${EXTRA[@]}" "$@"\n'
    )
    template.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
"""
        + resource_setup
        + """exec "$TEST_PYTHON" - "$@" <<'PY'
import json, os, sys
from pathlib import Path
fields = json.loads(os.environ['TEST_CAPTURE_FIELDS'])
Path(os.environ['TEST_CAPTURE']).write_text(json.dumps({
    'env': {key: os.environ.get(key) for key in fields}, 'args': sys.argv[1:]
}))
PY
"""
    )
    for relative in (
        "data/codecontests_checkers_multiturn_filtered_20261013_timelimit/train.parquet",
        "data/codecontests_checkers_multiturn_filtered_20261013_timelimit/valid.parquet",
        "data/codecontestsplus_runtime/testlib.h",
    ):
        path = checkout / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    capture = tmp_path / "captured.json"
    env = {key: value for key, value in os.environ.items() if key not in CAPTURE_FIELDS}
    env.pop("TMAX_AGENT_CONFIG", None)
    env.update(
        VERL_DIR=str(checkout),
        TEST_PYTHON=sys.executable,
        TEST_CAPTURE=str(capture),
        TEST_CAPTURE_FIELDS=json.dumps(CAPTURE_FIELDS),
        CXX="true",
    )
    env.update(overrides or {})
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/hope" / experiment), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
    )
    return result, json.loads(capture.read_text()) if capture.exists() else None


def _compose_experiment(captured):
    env = captured["env"]
    # Compose the real selected YAML with the template's diagnostic fields and
    # the actual experiment argv. No trainer/worker objects are constructed.
    overrides = [f"actor_rollout_ref.actor.megatron.{field}={env[field.upper()]}" for field in METRIC_FIELDS]
    overrides += [
        f"trainer.v1.trainer_mode={env['TRAINER_MODE']}",
        f"data.train_batch_size={env['TRAIN_BATCH_SIZE']}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={env['PPO_MINI_BATCH_SIZE']}",
        *captured["args"],
    ]
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        return compose(config_name=env["VERL_CONFIG_NAME"], overrides=overrides)


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_experiments_enable_moe_metrics_every_update_with_separate_pools(tmp_path, experiment):
    result, captured = _run_experiment(tmp_path, experiment)
    assert result.returncode == 0, result.stderr
    env = captured["env"]
    assert env["PARAMETER_METRICS_INTERVAL"] == env["HIDDEN_STATE_METRICS_INTERVAL"] == "1"
    for field in ("PARAMETER_METRICS_INCLUDE", "GRADIENT_METRICS_INCLUDE", "UPDATE_METRICS_INCLUDE"):
        assert json.loads(env[field]) == ["*.mlp", "*.mlp.*"]
    assert json.loads(env["HIDDEN_STATE_METRICS_INCLUDE"]) == ["*.mlp"]
    for field in ("USE_KL_LOSS", "USE_KL_IN_REWARD"):
        assert env[field] == "false"
    assert env["KL_COEF"] == env["KL_LOSS_COEF"] == "0"
    assert env["ROUTING_REPLAY_MODE"] == "disabled"
    assert env["ENABLE_ROUTING_DRIFT_METRIC"] == env["ENABLE_ROLLOUT_ROUTING_REPLAY"] == "true"

    config = _compose_experiment(captured)
    assert config.trainer.use_v1
    assert config.trainer.v1.trainer_mode == "separate_async"
    assert not config.actor_rollout_ref.hybrid_engine
    assert not config.trainer.v1.separate_async.hybrid_rollout.enable_switch
    assert config.actor_rollout_ref.rollout.nnodes == 1
    assert config.actor_rollout_ref.rollout.n_gpus_per_node == 8
    assert config.actor_rollout_ref.rollout.checkpoint_engine.backend == "nccl"
    assert config.data.train_batch_size == (
        config.trainer.v1.separate_async.parameter_sync_step * config.actor_rollout_ref.actor.ppo_mini_batch_size
    )
    assert config.trainer.v1.separate_async.parameter_sync_step == 4
    if experiment.startswith("math/"):
        assert config.trainer.nnodes == 1
        assert config.actor_rollout_ref.rollout.agent.default_agent_loop == "single_turn_agent"
        assert not config.actor_rollout_ref.rollout.multi_turn.enable
        assert env["CUSTOM_REWARD_FUNCTION_PATH"] == ""
        assert not any("tmax" in argument.lower() for argument in captured["args"])
    else:
        assert config.trainer.nnodes == 1
        assert int(env["ACTOR_TP"]) * int(env["ACTOR_PP"]) * int(env["ACTOR_CP"]) == 8
        assert config.actor_rollout_ref.rollout.multi_turn.enable
        assert config.actor_rollout_ref.rollout.agent.default_agent_loop == "codecontests_tool_agent"
        assert config.actor_rollout_ref.rollout.multi_turn.format == "qwen3_coder"


@pytest.mark.parametrize("experiment", EXPERIMENTS)
def test_independent_lists_custom_intervals_and_cli_overrides_are_preserved(tmp_path, experiment):
    result, captured = _run_experiment(
        tmp_path,
        experiment,
        overrides={
            "PARAMETER_METRICS_INTERVAL": "2",
            "PARAMETER_METRICS_INCLUDE": '["*.mlp.router"]',
            "GRADIENT_METRICS_INCLUDE": '["*.mlp.experts.*"]',
            "UPDATE_METRICS_INCLUDE": "[]",
            "HIDDEN_STATE_METRICS_INTERVAL": "3",
            "HIDDEN_STATE_METRICS_INCLUDE": '["decoder.layers.0.mlp", "decoder.layers.20.mlp"]',
            "TRAIN_BATCH_SIZE": "64",
            "PPO_MINI_BATCH_SIZE": "8",
        },
        args=["trainer.total_training_steps=7"],
    )
    assert result.returncode == 0, result.stderr
    assert captured["args"][-1] == "trainer.total_training_steps=7"
    config = _compose_experiment(captured)
    engine = config.actor_rollout_ref.actor.megatron
    assert engine.parameter_metrics_interval == 2
    assert list(engine.parameter_metrics_include) == ["*.mlp.router"]
    assert list(engine.gradient_metrics_include) == ["*.mlp.experts.*"]
    assert list(engine.update_metrics_include) == []
    assert engine.hidden_state_metrics_interval == 3
    assert list(engine.hidden_state_metrics_include) == ["decoder.layers.0.mlp", "decoder.layers.20.mlp"]
    assert config.trainer.v1.separate_async.parameter_sync_step == 8
    assert config.trainer.total_training_steps == 7


@pytest.mark.parametrize("experiment", EXPERIMENTS)
@pytest.mark.parametrize("mini_batch", ["0", "7"])
def test_invalid_async_batch_alignment_stops_before_template(tmp_path, experiment, mini_batch):
    result, captured = _run_experiment(
        tmp_path, experiment, overrides={"TRAIN_BATCH_SIZE": "32", "PPO_MINI_BATCH_SIZE": mini_batch}
    )
    assert result.returncode != 0
    assert "positive multiple" in result.stderr
    assert captured is None
