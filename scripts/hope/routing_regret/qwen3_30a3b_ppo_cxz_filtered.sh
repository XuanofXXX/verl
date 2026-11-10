#!/usr/bin/env bash
# PPO counterpart of qwen3_30a3b_grpo_cxz_filtered.sh, with the same data and routing metrics.
# Submit from scripts/hope: bash run.sh routing_regret/qwen3_30a3b_ppo_cxz_filtered.sh
# Critic settings: verl/trainer/config/ppo_qwen3_30a3b_trainer.yaml.
set -euo pipefail

# SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# export VERL_DIR="$(cd -- "${SCRIPT_DIR}/../../.." && pwd)"
export VERL_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl"
cd "${VERL_DIR}/scripts/hope"

export VERL_CONFIG_PATH="${VERL_DIR}/verl/trainer/config"
export VERL_CONFIG_NAME=ppo_qwen3_30a3b_trainer
export ADV_ESTIMATOR=gae
export POLICY_LOSS_MODE=vanilla
export TRAINER_MODE=sync

export RUN_PREFIX="math_filtered"
export WANDB_TAGS="REIS"
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true

export ENABLE_POLICY_ROUTER_DRIFT=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_REGRET_IS=false
export REGRET_IS_LAMBDA=0.1
export REGRET_IS_MIN_WEIGHT=0.05

# 过滤后训练集（16189 题，去 1728 道 8/8 饱和题）
export TRAIN_DATA_PATH="${VERL_DIR}/data/dapo_filter/dapo-17k_filtered_no8of8.parquet"

export TEST_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/merged_test_dataset.parquet,
"

export MAX_PROMPT_LENGTH=2048
export MAX_RESPONSE_LENGTH=$((1024 * 10))
export ACTOR_PP=2

# Actor/ref checkpoint loading follows the GRPO baseline; critic initializes from HF weights.
bash qwen3_30a3b_template.sh
