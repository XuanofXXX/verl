#!/usr/bin/env bash
set -euo pipefail


export VERL_DIR=${VERL_DIR:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl"}
cd "${VERL_DIR}/scripts/hope"

export RUN_PREFIX=alfworld
export WANDB_TAGS="alfworld"
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/alfworld/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH:-"${VERL_DIR}/data/alfworld/valid_seen.parquet,${VERL_DIR}/data/alfworld/valid_unseen.parquet"}
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=false
export ENABLE_ROUTING_DRIFT_METRIC=false
export ENABLE_POLICY_ROUTER_DRIFT=False
export ENABLE_REGRET_IS=false
export ENABLE_THINKING=False
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
# Includes all model actions and intervening observations across an episode.
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
export ACTOR_PP=${ACTOR_PP:-2}

export VERL_CONFIG_NAME=ppo_alfworld_trainer.yaml
bash qwen3_30a3b_template.sh "$@"
