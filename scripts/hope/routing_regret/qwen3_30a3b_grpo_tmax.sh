#!/usr/bin/env bash
set -euo pipefail

# Hope stages experiment scripts outside the checkout.
export VERL_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl"
cd "${VERL_DIR}/scripts/hope"
export RUN_PREFIX=tmax
export VERL_CONFIG_PATH="${VERL_DIR}/verl/trainer/config"
export VERL_CONFIG_NAME=ppo_tmax.yaml
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/tmax/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH-"${VERL_DIR}/data/tmax/valid.parquet"}
# TMaxAgentLoop computes reward from the final sandbox state before deletion.
export CUSTOM_REWARD_FUNCTION_PATH=""

export ADV_ESTIMATOR=grpo
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true
export ENABLE_REGRET_IS=false

# Match qwen3_30a3b_grpo_codecontests.sh, including template defaults.
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
# Shared by all assistant turns and terminal observations.
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
export ROLLOUT_N=${ROLLOUT_N:-8}
export ACTOR_PP=${ACTOR_PP:-2}

# Probe each actual worker before the template loads a model or starts Ray.
"${VERL_DIR}/.venv/bin/python" "${VERL_DIR}/examples/tmax/probe_sandbox.py" \
    --require-docker \
    --output "${VERL_DIR}/output/tmax_preflight/${AFO_APPID:-local}_$(hostname).json"

bash qwen3_30a3b_template.sh
