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


def template_args(tmp_path, *overrides, **env_vars):
    bin_dir = tmp_path / ".venv/bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "activate").write_text('export PATH="$VERL_DIR/.venv/bin:$PATH"\n')
    python = bin_dir / "python3"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    python.chmod(0o755)
    env = {
        **os.environ,
        "AFO_ENV_CLUSTER_SPEC": "",
        "VERL_DIR": str(tmp_path),
        "VERL_OUTPUT_DIR": str(tmp_path / "runs"),
        "VERL_CONFIG_PATH": "",
        "VERL_CONFIG_NAME": "",
        "RUN_PREFIX": "dispatch",
        "TRAINER_MODE": "separate_async",
        "ACTOR_NNODES": "2",
        "ROLLOUT_NNODES": "2",
        "ROUTING_REPLAY_MODE": "R3",
        "LOGPROB_DECOMPOSITION_INTERVAL": "4",
        "PRECOMPUTE_OLD_LOG_PROBS": "true",
        **env_vars,
    }
    result = subprocess.run(
        ["bash", ROOT / "scripts/hope/qwen3_30a3b_template.sh", "--check", *overrides],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    return result.stdout.splitlines()


@pytest.mark.parametrize("log_prob_budget,expected", [("", "16384"), ("12288", "12288")])
def test_log_prob_budget_is_independent_of_actor_update(tmp_path, log_prob_budget, expected):
    args = template_args(
        tmp_path,
        PPO_MAX_TOKEN_LEN_PER_GPU="16384",
        ACTOR_UPDATE_MAX_TOKEN_LEN_PER_GPU="14336",
        LOG_PROB_MAX_TOKEN_LEN_PER_GPU=log_prob_budget,
    )
    assert "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=14336" in args
    for role in ("rollout", "ref"):
        assert f"actor_rollout_ref.{role}.log_prob_max_token_len_per_gpu={expected}" in args


@pytest.mark.parametrize("threshold", ["", "10", "null"])
@pytest.mark.parametrize(
    "mode,module,config_name",
    [
        ("sync", "verl.trainer.main_ppo", "ppo_megatron_trainer.yaml"),
        ("separate_async", "verl.trainer.main_ppo", "ppo_megatron_trainer.yaml"),
        ("fully_async", "verl.experimental.fully_async_policy.fully_async_main", "fully_async_ppo_megatron_trainer"),
    ],
)
def test_template_dispatches_trainer_and_config(tmp_path, mode, module, config_name, threshold):
    override = "trainer.experiment_name='two words'"
    args = template_args(tmp_path, override, TRAINER_MODE=mode, MAX_OFF_POLICY_THRESHOLD=threshold)
    assert "actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval=4" in args
    assert ("trainer.v1.separate_async.precompute_old_log_probs=true" in args) == (mode == "separate_async")
    assert args[:2] == ["-m", module]
    assert f"--config-name={config_name}" in args
    assert args[-4:] == [override, "--cfg", "job", "--resolve"]
    assert not (tmp_path / "runs").exists()
    threshold_args = [arg for arg in args if arg.startswith("trainer.v1.sampler.max_off_policy_threshold=")]
    assert threshold_args == (
        [f"trainer.v1.sampler.max_off_policy_threshold={threshold}"] if mode == "separate_async" and threshold else []
    )
    if mode == "fully_async":
        assert f"--config-path={tmp_path}/verl/experimental/fully_async_policy/config" in args
        assert "data.train_batch_size=0" in args
        assert "trainer.v1.trainer_mode=fully_async" not in args
    else:
        assert f"--config-path={tmp_path}/verl/trainer/config" in args
        assert f"trainer.v1.trainer_mode={mode}" in args


@pytest.mark.parametrize(
    "ep,etp,experts,capabilities,enabled,check,expect_flex",
    [
        (8, 1, 256, "8.0\n8.0", "", False, True),
        (2, 2, 256, "8.0", "1", False, True),
        (2, 1, 128, "", "", True, True),
        (1, 1, 128, "8.0", "", False, False),
        (8, 2, 128, "8.0", "", False, False),
        (1, 8, 128, "8.0", "", False, False),
        (1, 2, 256, "8.0", "", False, False),
        (8, 1, 0, "8.0", "", False, False),
        (8, 1, 256, "9.0", "", False, False),
        (8, 1, 256, "8.0", "0", True, False),
    ],
)
def test_a100_deepep_dispatcher_defaults(tmp_path, ep, etp, experts, capabilities, enabled, check, expect_flex):
    model_config = {"text_config": {"num_experts": experts, "num_experts_per_tok": 8}}
    (tmp_path / "config.json").write_text(json.dumps(model_config))
    start = SOURCE.index("# DeepEP V1")
    end = SOURCE.index('[[ "$actor_vpp"', start)
    args = run_shell(
        'ACTOR_MEGATRON=()\nnvidia-smi() { echo "$GPU_CAPS"; }\n'
        + SOURCE[start:end]
        + 'printf "%s\\n" "${ACTOR_MEGATRON[@]}"',
        actor_ep=str(ep),
        actor_etp=str(etp),
        MODEL_PATH=str(tmp_path),
        GPU_CAPS=capabilities,
        ENABLE_DEEPEP=enabled,
        config_check=str(check).lower(),
    )
    prefix = "+actor_rollout_ref.actor.megatron.override_transformer_config."
    expected = [
        prefix + "moe_token_dispatcher_type=flex",
        prefix + "moe_flex_dispatcher_backend=deepep",
        prefix + "moe_deepep_num_sms=20",
    ]
    assert args == (expected if expect_flex else [""])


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
    end = SOURCE.index("\nfi\n", start) + len("\nfi")
    result = run_shell(
        "TRAINER=()\n" + SOURCE[start:end] + '\nprintf "%s\\n" "${TRAINER[@]}"',
        total_training_steps=steps,
        total_training_epochs=epochs,
    )
    assert result == [expected]


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_vllm_stats_configuration_is_optional_and_passed_to_workers(tmp_path, enabled):
    start = SOURCE.index("# Optional per-experiment vLLM throughput log.")
    end = SOURCE.index("\nfi\n", start) + len("\nfi")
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


@pytest.mark.parametrize("mode", ["R3", "R2.5", "R2", "disabled"])
@pytest.mark.parametrize("interval", ["", "1", "4"])
def test_logprob_decomposition_override_supports_native_v1(mode, interval):
    start = SOURCE.index("# Optional R3 log-probability decomposition diagnostics.")
    end = SOURCE.index("# TMax trial logs", start)
    program = "TRAINER_MODE=separate_async\nEXTRA=()\n" + SOURCE[start:end] + '\nprintf "%s\\n" "${EXTRA[@]}"'
    if interval and mode == "R2":
        with pytest.raises(subprocess.CalledProcessError) as exc:
            run_shell(program, ROUTING_REPLAY_MODE=mode, LOGPROB_DECOMPOSITION_INTERVAL=interval)
        assert "requires ROUTING_REPLAY_MODE=R3" in exc.value.stderr
    else:
        args = run_shell(program, ROUTING_REPLAY_MODE=mode, LOGPROB_DECOMPOSITION_INTERVAL=interval)
        assert args == (
            [
                f"actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval={interval}",
                "trainer.v1.logprob_decomposition_sample_fraction=0.125",
            ]
            if interval
            else [""]
        )


@pytest.mark.parametrize(
    "base_url,key,expected",
    [
        ("", "", "file-key"),
        ("https://api.wandb.ai", "environment-key", "environment-key"),
        ("http://local.invalid:9090", "", ""),
    ],
)
def test_cloud_credentials_are_scoped_to_cloud(tmp_path, base_url, key, expected):
    repo = tmp_path / "code/verl"
    repo.mkdir(parents=True)
    config = tmp_path / "wandb_local"
    config.mkdir()
    (config / "cloud.key").write_text("file-key\n")
    start = SOURCE.index("export WANDB_BASE_URL=")
    end = SOURCE.index("TRACKING_BACKENDS=(", start)
    assert run_shell(
        SOURCE[start:end] + 'printf "%s\\n" "$WANDB_API_KEY"',
        VERL_DIR=str(repo),
        WANDB_BASE_URL=base_url,
        WANDB_API_KEY=key,
    ) == [expected]


@pytest.mark.parametrize(
    "host,expected", [("zw05-data-k8s-gpu-a100-node0040.mt", "zw05-data-k8s-gpu-a100-node0040.mt"), ("", "unknown")]
)
def test_ray_advertises_physical_host_on_head_and_workers(host, expected):
    setup = SOURCE[SOURCE.index("    ray_host=unknown") : SOURCE.index('    ray_head_ready="$LOG_DIR/ray_head_ready"')]
    result = run_shell("node_rank=0\n" + setup + '\necho "$ray_host_resource"', K8S_NODE_NAME=host)
    assert json.loads(result[-1]) == {f"verl_host:{expected}": 1}
    for command in ("ray start --head", "ray start --address="):
        assert '--resources="$ray_host_resource"' in SOURCE.split(command, 1)[1].splitlines()[0]


@pytest.mark.parametrize("mode", ["sync", "separate_async"])
def test_template_builds_v1_resource_overrides_without_starting_services(tmp_path, mode):
    args = template_args(
        tmp_path,
        TRAINER_MODE=mode,
        TRAIN_BATCH_SIZE="32",
        PPO_MINI_BATCH_SIZE="8",
        PARAMETER_SYNC_STEP="",
        HYBRID_ROLLOUT_ENABLE_SWITCH="false",
    )
    assert f"trainer.v1.trainer_mode={mode}" in args
    sync_steps = [arg for arg in args if arg.startswith("trainer.v1.separate_async.parameter_sync_step=")]
    if mode == "separate_async":
        assert sync_steps == ["trainer.v1.separate_async.parameter_sync_step=4"]
        assert "trainer.v1.separate_async.hybrid_rollout.enable_switch=false" in args
        assert "actor_rollout_ref.hybrid_engine=${trainer.v1.separate_async.hybrid_rollout.enable_switch}" in args
    else:
        assert not sync_steps
