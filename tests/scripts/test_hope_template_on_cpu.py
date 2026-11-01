# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Validate shared template options without executing cluster bootstrap."""

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "scripts/hope/qwen3_30a3b_template.sh").read_text()


def run_shell(program, **overrides):
    env = dict(os.environ)
    env.update(overrides)
    return subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + program], env=env, capture_output=True, text=True, check=True, timeout=10
    ).stdout.splitlines()


@pytest.mark.parametrize("value,expected", [("", []), ("false", ["false", "false"]), ("true", ["true", "true"])])
def test_thinking_option_reaches_both_data_and_agent(value, expected):
    start = SOURCE.index('if [ -n "${ENABLE_THINKING}" ]')
    end = SOURCE.index("# ----- algorithm -----", start)
    result = run_shell("DATA=()\n" + SOURCE[start:end] + '\nprintf "%s\\n" "${DATA[@]}"', ENABLE_THINKING=value)
    assert [line.split("=", 1)[1] for line in result if line] == expected
    if expected:
        assert result[0].startswith("data.enable_thinking=")
        assert result[1].startswith("+data.apply_chat_template_kwargs.enable_thinking=")


@pytest.mark.parametrize(
    "steps,epochs,expected",
    [
        ("9", "3", "trainer.total_training_steps=9"),
        ("", "3", "trainer.total_epochs=3"),
        ("", "", "trainer.total_training_steps=500"),
    ],
)
def test_training_duration_priority(steps, epochs, expected):
    start = SOURCE.index('if [ -n "${total_training_steps}" ]')
    end = SOURCE.index("\nEXTRA=(", start)
    result = run_shell(
        "TRAINER=()\n" + SOURCE[start:end] + '\nprintf "%s\\n" "${TRAINER[@]}"',
        total_training_steps=steps,
        total_training_epochs=epochs,
    )
    assert result == [expected]


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_vllm_stats_configuration_is_optional_and_passed_to_workers(tmp_path, enabled):
    start = SOURCE.index("# Optional per-experiment vLLM throughput log.")
    end = SOURCE.index("# ----- separate async resource allocation", start)
    result = run_shell(
        "EXTRA=()\n" + SOURCE[start:end] + '\nprintf "%s\\n" "${EXTRA[@]}"',
        LOG_DIR=str(tmp_path),
        node_rank="0",
        VLLM_STATS_TO_FILE=enabled,
    )
    path = tmp_path / "vllm_logging_rank0.json"
    if enabled == "0":
        assert not path.exists()
        assert result == [""]
        return
    config = json.loads(path.read_text())
    assert config["handlers"]["stats"]["filename"] == str(tmp_path / "rollout.log")
    assert config["loggers"]["vllm.v1.metrics.loggers"]["handlers"] == ["stats"]
    assert any("runtime_env.env_vars.VLLM_LOGGING_CONFIG_PATH=" in arg for arg in result)
    assert "actor_rollout_ref.rollout.disable_log_stats=false" in result


def test_template_uses_environment_credentials_and_redacts_bootstrap_logs():
    assert not any(
        line.startswith(("export WANDB_API_KEY=", "export SWANLAB_API_KEY=")) for line in SOURCE.splitlines()
    )
    command = next(line for line in SOURCE.splitlines() if line.startswith("env | sed -E"))
    result = run_shell(command, WANDB_API_KEY="test-wandb-secret", SWANLAB_API_KEY="test-swanlab-secret")
    assert "WANDB_API_KEY=<redacted>" in result
    assert "SWANLAB_API_KEY=<redacted>" in result
    assert all("test-wandb-secret" not in line and "test-swanlab-secret" not in line for line in result)
