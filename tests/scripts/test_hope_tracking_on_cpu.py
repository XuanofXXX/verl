# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Check tracking configuration without executing cluster bootstrap or using credentials."""

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

from verl.utils.tracking import Tracking
from verl.utils.wandb_retry import wait_wandb

ROOT = Path(__file__).resolve().parents[2]
METADATA = {
    "SWANLAB_PROJ_NAME": "PROJECT_NAME",
    "SWANLAB_EXP_NAME": "WANDB_RUN_NAME",
    "SWANLAB_TAGS": "WANDB_TAGS",
    "SWANLAB_GROUP": "WANDB_RUN_GROUP",
    "SWANLAB_JOB_TYPE": "WANDB_JOB_TYPE",
    "SWANLAB_DESCRIPTION": "WANDB_NOTES",
    "SWANLAB_WORKSPACE": "WANDB_ENTITY",
}


def _tracking_env(overrides):
    source = (ROOT / "scripts/hope/qwen3_30a3b_template.sh").read_text()
    # Only execute credential-free configuration blocks, never the full template.
    selection = "TRACKING_BACKENDS=" + source.split("TRACKING_BACKENDS=", 1)[1].split("export NLTK_DATA=", 1)[0]
    name = next(line for line in source.splitlines() if line.startswith("export WANDB_RUN_NAME="))
    metadata = "project_name=" + source.split("\nproject_name=", 1)[1].split("\nVERL_DIR=", 1)[0]
    logdirs = "export SWANLAB_LOG_DIR=" + source.split("export SWANLAB_LOG_DIR=", 1)[1].split("\n", 1)[0]
    capture = "\n".join(["set -euo pipefail", selection, name, metadata, logdirs, "exec \"$TEST_PYTHON\" - <<'PY'"])
    fields = [
        *METADATA,
        "WANDB_RUN_NAME",
        "WANDB_MODE",
        "SWANLAB_MODE",
        "SWANLAB_LOG_DIR",
        "TRACKING_LOGGERS",
        "wandb_live_sync",
    ]
    capture += "\nimport json, os\nprint(json.dumps({key: os.environ.get(key) for key in " + repr(fields) + "}))\nPY\n"
    # TRACKING_LOGGERS is a shell variable, so export it just for the capture.
    capture = capture.replace('exec "$TEST_PYTHON"', 'export TRACKING_LOGGERS wandb_live_sync\nexec "$TEST_PYTHON"')
    env = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB_", "SWANLAB_", "VERL_WANDB_"))}
    env.update(TEST_PYTHON=sys.executable, RUN_NAME="derived-run", PROJECT_NAME="test-project", LOG_DIR="/tmp/test-run")
    env.update(overrides)
    result = subprocess.run(["bash", "-c", capture], env=env, text=True, capture_output=True, check=True, timeout=20)
    return json.loads(result.stdout)


@pytest.mark.parametrize(
    "overrides,backends,wandb_mode,swanlab_mode",
    [
        ({}, ["wandb"], "offline", None),
        ({"WANDB_API_KEY": ""}, ["wandb"], "offline", None),
        ({"WANDB_MODE": "online"}, ["wandb"], "online", None),
        ({"WANDB_CHECK_ONLY": "1"}, ["wandb"], None, None),
        ({"WANDB_RESUME": "allow"}, ["wandb"], None, None),
        ({"SWANLAB_API_KEY": "test-key"}, ["wandb", "swanlab"], "offline", "cloud"),
        (
            {"WANDB_MODE": "offline", "SWANLAB_API_KEY": "test-key", "SWANLAB_MODE": "offline"},
            ["wandb", "swanlab"],
            "offline",
            "offline",
        ),
    ],
)
def test_backends_and_modes_are_independent(overrides, backends, wandb_mode, swanlab_mode):
    env = _tracking_env(overrides)
    assert list(OmegaConf.from_dotlist(["logger=" + env["TRACKING_LOGGERS"]]).logger) == [
        "console",
        "tensorboard",
        *backends,
    ]
    assert env["WANDB_MODE"] == wandb_mode
    assert env["SWANLAB_MODE"] == swanlab_mode
    assert env["wandb_live_sync"] == ("1" if wandb_mode == "offline" and "WANDB_MODE" not in overrides else "0")


def test_explicit_offline_writer_can_enable_template_uploader():
    env = _tracking_env({"WANDB_MODE": "offline", "VERL_WANDB_LIVE_SYNC": "1"})
    assert env["WANDB_MODE"] == "offline" and env["wandb_live_sync"] == "1"


@pytest.mark.parametrize("explicit", [None, "custom", ""])
def test_metadata_inheritance_and_swanlab_priority(explicit):
    overrides = {wandb: "old-" + wandb.lower() for wandb in METADATA.values()}
    if explicit is not None:
        overrides.update(dict.fromkeys(METADATA, explicit))
    env = _tracking_env(overrides)
    for swanlab, wandb in METADATA.items():
        assert env[swanlab] == (overrides[wandb] if explicit is None else explicit)


def test_project_and_logdir_fallbacks():
    env = _tracking_env({"PROJECT_NAME": "", "WANDB_PROJECT": "legacy-project", "SWANLAB_LOGDIR": "/tmp/custom log"})
    assert env["SWANLAB_PROJ_NAME"] == "legacy-project"
    assert env["SWANLAB_EXP_NAME"] == "derived-run"
    assert env["SWANLAB_LOG_DIR"] == "/tmp/custom log"


def test_tracking_passes_synced_metadata_to_swanlab(monkeypatch):
    env = _tracking_env(
        {
            "SWANLAB_API_KEY": "test-key",
            "WANDB_RUN_NAME": "display-name",
            "WANDB_TAGS": "a, b,,c",
            "WANDB_RUN_GROUP": "group",
            "WANDB_JOB_TYPE": "train",
            "WANDB_NOTES": "notes",
            "WANDB_ENTITY": "team",
        }
    )
    for key, value in env.items():
        if value is not None:
            monkeypatch.setenv(key, value)
    swanlab = MagicMock()
    monkeypatch.setitem(sys.modules, "swanlab", swanlab)
    tracking = Tracking("fallback-project", "fallback-name", default_backend=["swanlab"])
    wait_wandb(timeout=10)
    kwargs = swanlab.init.call_args.kwargs
    assert kwargs["project"] == "test-project"
    assert kwargs["experiment_name"] == "display-name"
    assert kwargs["tags"] == ["a", "b", "c"]
    assert kwargs["group"] == "group"
    assert kwargs["job_type"] == "train"
    assert kwargs["description"] == "notes"
    assert kwargs["workspace"] == "team"
    tracking.finish()
    wait_wandb(timeout=10)


def test_v1_logs_to_offline_wandb_and_cloud_swanlab(monkeypatch):
    from verl.trainer.ppo.v1.trainer_base import PPOTrainer

    env = _tracking_env(
        {
            "WANDB_MODE": "offline",
            "SWANLAB_API_KEY": "test-key",
            "WANDB_RUN_NAME": "shared-name",
            "WANDB_TAGS": "grpo,math",
        }
    )
    for key, value in env.items():
        if value is not None:
            monkeypatch.setenv(key, value)
    wandb, swanlab = MagicMock(), MagicMock()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setitem(sys.modules, "swanlab", swanlab)
    monkeypatch.setattr("verl.utils.tracking._TensorboardAdapter", MagicMock())
    monkeypatch.setattr("verl.trainer.ppo.v1.trainer_base.SkipManager.init", MagicMock())
    trainer = MagicMock()
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "logger": OmegaConf.from_dotlist(["logger=" + env["TRACKING_LOGGERS"]]).logger,
                "project_name": "test-project",
                "experiment_name": "timestamp_shared-name",
                "log_gpu_util": False,
                "val_before_train": True,
                "val_only": True,
            }
        }
    )
    trainer.global_steps = 0
    trainer._validate.return_value = {"val/smoke": 1.0}

    PPOTrainer.fit(trainer, MagicMock())
    wait_wandb(timeout=10)

    assert wandb.init.call_args.kwargs["name"] == "shared-name"
    assert swanlab.init.call_args.kwargs["experiment_name"] == "shared-name"
    assert swanlab.init.call_args.kwargs["tags"] == ["grpo", "math"]
    assert swanlab.init.call_args.kwargs["mode"] == "cloud"
    assert os.environ["WANDB_MODE"] == "offline"
    for sdk in (wandb, swanlab):
        sdk.log.assert_called_once_with(data={"val/smoke": 1.0}, step=0)
    trainer.logger.finish()
    wait_wandb(timeout=10)
