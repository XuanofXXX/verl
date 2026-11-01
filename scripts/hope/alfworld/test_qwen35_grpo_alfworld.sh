#!/usr/bin/env bash
set -euo pipefail


########## Environment & Model ##########
# Hope may stage this file outside the checkout.
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}

cd "${VERL_DIR}/scripts/hope"


########## Data Path & Config Path ##########
export VERL_CONFIG_PATH="${VERL_DIR}/verl/trainer/config"
export VERL_CONFIG_NAME=ppo_alfworld_trainer.yaml
export CUSTOM_REWARD_FUNCTION_PATH=""
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/alfworld/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH-"${VERL_DIR}/data/alfworld/valid_seen.parquet,${VERL_DIR}/data/alfworld/valid_unseen.parquet"}
export MODEL_NAME=qwen35_35b_a3b
export ENABLE_THINKING=false
export MODEL_PATH=${MODEL_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"}
# Load HF weights through Megatron Bridge instead of a Qwen3 checkpoint.
export DIST_CKPT_PATH=""


########## Exp name settings ##########
export RUN_PREFIX=profile_alfworld_grpo_no_kl_separate
export WANDB_TAGS="qwen35_35b_a3b,alfworld,grpo_no_kl,separate_async,profile"


########## Metric observation ##########
# Collect rollout routes for diagnostics; actor replay is disabled below.
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true


########## Performance collection toolbar ##########
# PROFILE_ENABLE=false disables detailed traces and the per-node GPU CSV sampler.
# Stage timings (timing_s/*) remain in log_rank0.log / TensorBoard / W&B.
export PROFILE_ENABLE=${PROFILE_ENABLE:-true}
export PROFILE_STEPS=${PROFILE_STEPS:-'[5]'}
export PROFILE_RANKS=${PROFILE_RANKS:-'[0]'}
export PROFILE_ROLLOUT_RANKS=${PROFILE_ROLLOUT_RANKS:-'[0]'}
export PROFILE_ALL_RANKS=${PROFILE_ALL_RANKS:-false}
export PROFILE_CONTENTS=${PROFILE_CONTENTS:-'[cpu,cuda,memory]'}
export PROFILE_GPU_INTERVAL_MS=${PROFILE_GPU_INTERVAL_MS:-500}
# Traces and per-node GPU CSV files are saved under ${LOG_DIR}/profile.


########## Algorithm ##########
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=vanilla
export USE_KL_LOSS=false
export KL_LOSS_COEF=0
export USE_KL_IN_REWARD=false
export KL_COEF=0
export ENABLE_REGRET_IS=false
export ENABLE_RSPO=false


########## Rollout ##########
export FILTER_GROUPS_ENABLE=true
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
# Includes actions and intervening observations over the whole episode.
# The existing agent config allows 50 actions, with 128 generated tokens each.
export MAX_RESPONSE_LENGTH=$((1024 * 16))
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}
export ROLLOUT_N=${ROLLOUT_N:-16}


########## Training ##########
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}
export TEST_FREQ=${TEST_FREQ:-15}
export TRAINER_MODE=separate_async
export ACTOR_NNODES=${ACTOR_NNODES:-1}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
export ACTOR_TP=1
export ACTOR_PP=1
export ACTOR_CP=8
export ACTOR_EP=8
export ACTOR_ETP=1
export ROLLOUT_TP=8
export ROLLOUT_DP=1
export ROLLOUT_EP=8
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((( (MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * ${PPO_MICRO_BATCH_SIZE_PER_GPU:-1} + ACTOR_CP - 1) / ACTOR_CP))}

# Shared profiler and separate_async overrides are assembled by the template.
bash qwen3_30a3b_template.sh trainer.use_v1=true "$@"
