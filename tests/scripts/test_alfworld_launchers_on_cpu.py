# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Check ALFWorld launch settings without starting training or cluster services."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = sorted((ROOT / "scripts/hope/alfworld").glob("*.sh")) + sorted(
    (ROOT / "scripts/hope/routing_regret").glob("*alfworld*.sh")
)
FIELDS = (
    "VERL_CONFIG_NAME",
    "TRAIN_DATA_PATH",
    "TEST_DATA_PATH",
    "ROUTING_REPLAY_MODE",
    "ENABLE_ROLLOUT_ROUTING_REPLAY",
    "ENABLE_THINKING",
    "FILTER_GROUPS_ENABLE",
    "TRAINER_MODE",
    "PROFILE_ENABLE",
    "DIST_CKPT_PATH",
    "TRAIN_BATCH_SIZE",
    "PPO_MINI_BATCH_SIZE",
)


def capture(tmp_path, script):
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    template = tmp_path / "scripts/hope/qwen3_30a3b_template.sh"
    template.parent.mkdir(parents=True)
    template.write_text(
        """#!/usr/bin/env bash
exec "$TEST_PYTHON" - "$@" <<'PYTHON'
import json, os, sys
fields = json.loads(os.environ['TEST_FIELDS'])
print(json.dumps({'args': sys.argv[1:], 'env': {k: os.environ.get(k) for k in fields}}))
PYTHON
"""
    )
    env = {key: value for key, value in os.environ.items() if key not in FIELDS}
    env.update(VERL_DIR=str(tmp_path), TEST_PYTHON=sys.executable, TEST_FIELDS=json.dumps(FIELDS))
    return subprocess.run(
        ["bash", str(script), "trainer.total_training_steps=2"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda p: p.name)
def test_launchers_select_alfworld_and_forward_overrides(tmp_path, monkeypatch, script):
    result = capture(tmp_path, script)
    assert result.returncode == 0, result.stderr
    captured = json.loads(result.stdout.splitlines()[-1])
    env = captured["env"]
    assert env["VERL_CONFIG_NAME"] == "ppo_alfworld_trainer.yaml"
    assert env["ENABLE_THINKING"].lower() == "false"
    assert env["TRAIN_DATA_PATH"] == str(tmp_path / "data/alfworld/train.parquet")
    assert "valid_seen.parquet" in env["TEST_DATA_PATH"] and "valid_unseen.parquet" in env["TEST_DATA_PATH"]
    assert captured["args"][-1] == "trainer.total_training_steps=2"
    if "no_filter" in script.name:
        assert env["FILTER_GROUPS_ENABLE"] == "false"
    if script.name.startswith("test_"):
        assert env["PROFILE_ENABLE"] == "true"
    if "qwen35" in script.name or "ling3" in script.name:
        assert env["DIST_CKPT_PATH"] == ""
    monkeypatch.setenv("VERL_DIR", str(ROOT))
    overrides = [f"trainer.v1.trainer_mode={env['TRAINER_MODE'] or 'sync'}", *captured["args"]]
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name=env["VERL_CONFIG_NAME"], overrides=overrides)
    assert cfg.actor_rollout_ref.rollout.agent.default_agent_loop == "alfworld"
    assert cfg.actor_rollout_ref.rollout.multi_turn.enable
    assert cfg.trainer.total_training_steps == 2
    if "score" in script.name:
        assert cfg.actor_rollout_ref.rollout.score_centering_topk == 128
        assert cfg.actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs == 128
        assert not cfg.actor_rollout_ref.model.use_fused_kernels
        assert cfg.algorithm.norm_adv_by_std_in_grpo  # Preserve baseline advantages.


@pytest.mark.parametrize("mode", ["sync", "separate_async"])
def test_template_builds_v1_resource_overrides_without_starting_services(tmp_path, mode):
    template = (ROOT / "scripts/hope/qwen3_30a3b_template.sh").read_text()
    start = template.index("# ----- separate async resource allocation")
    end = template.index("# ----- performance collection", start)
    program = (
        "set -euo pipefail\nEXTRA=()\nppo_mini_batch_size=8\ntrain_batch_size=32\nrollout_n=16\n"
        + template[start:end]
        + '\nprintf "%s\\n" "${EXTRA[@]}"\n'
    )
    result = subprocess.run(
        ["bash", "-c", program],
        env=dict(os.environ, TRAINER_MODE=mode, ROLLOUT_GPU_MEM_UTIL="0.8"),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    if mode == "separate_async":
        assert "trainer.use_v1=true" in result.stdout
        assert "trainer.v1.separate_async.parameter_sync_step=4" in result.stdout
        assert "actor_rollout_ref.hybrid_engine=false" in result.stdout
    else:
        assert "trainer.use_v1" not in result.stdout
