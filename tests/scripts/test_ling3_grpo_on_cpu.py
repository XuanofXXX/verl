# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[2]


def capture(tmp_path, **overrides):
    if not (ROOT / "scripts/hope/math/ling3_grpo_math.sh").is_file():
        pytest.skip("Legacy Ling3 launcher is local-only")
    template = tmp_path / "scripts/hope/qwen3_30a3b_template.sh"
    template.parent.mkdir(parents=True)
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
"""
        + resource_setup
        + """exec "$TEST_PYTHON" - "$@" <<'PY'
import json, os, sys
fields = ['MODEL_PATH', 'ACTOR_TP', 'ACTOR_CP', 'ACTOR_EP', 'ROLLOUT_TP',
          'TRAINER_MODE', 'TRAIN_BATCH_SIZE', 'PPO_MINI_BATCH_SIZE',
          'ENABLE_ROLLOUT_ROUTING_REPLAY', 'ROUTING_REPLAY_MODE']
print(json.dumps({'args':sys.argv[1:], 'env':{k:os.environ[k] for k in fields}}))
PY
"""
    )
    env = dict(
        os.environ, VERL_DIR=str(tmp_path), TEST_PYTHON=sys.executable, TRAIN_BATCH_SIZE="16", PPO_MINI_BATCH_SIZE="8"
    )
    env.update(overrides)
    return subprocess.run(
        ["bash", str(ROOT / "scripts/hope/math/ling3_grpo_math.sh")],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_script_composes_v1_separate_async_and_supported_parallelism(tmp_path):
    result = capture(tmp_path)
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout.splitlines()[-1])
    env = data["env"]
    assert env["ACTOR_TP"] == env["ACTOR_CP"] == env["ROLLOUT_TP"] == "1"
    assert env["ACTOR_EP"] == "8"
    assert env["ENABLE_ROLLOUT_ROUTING_REPLAY"] == "true"
    assert env["ROUTING_REPLAY_MODE"] == "disabled"
    overrides = [
        f"trainer.v1.trainer_mode={env['TRAINER_MODE']}",
        f"data.train_batch_size={env['TRAIN_BATCH_SIZE']}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={env['PPO_MINI_BATCH_SIZE']}",
        *data["args"],
    ]
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_megatron_trainer", overrides=overrides)
    assert cfg.trainer.use_v1
    assert cfg.trainer.v1.trainer_mode == "separate_async"
    assert not cfg.actor_rollout_ref.hybrid_engine
    # TP=1 disables sequence parallelism when the V1 engine config is instantiated.
    from verl.workers.config.engine import McoreEngineConfig

    engine = McoreEngineConfig(tensor_model_parallel_size=int(env["ACTOR_TP"]))
    assert not engine.sequence_parallel
    assert cfg.trainer.v1.separate_async.parameter_sync_step == 2
    assert cfg.actor_rollout_ref.rollout.agent.default_agent_loop == "single_turn_agent"


@pytest.mark.parametrize("batch,mini", [(0, 8), (15, 8), (16, 0)])
def test_invalid_batch_fails_before_template(tmp_path, batch, mini):
    result = capture(tmp_path, TRAIN_BATCH_SIZE=str(batch), PPO_MINI_BATCH_SIZE=str(mini))
    assert result.returncode != 0
    assert "positive multiple" in result.stderr
