#!/usr/bin/env bash

set -euo pipefail


########## Environment & Model ##########
# DAPO-Math-17k 过滤版（去掉初始 policy 8/8 全对的 1728 道饱和题，见 data/dapo_filter/REPORT.md）。
# 过滤依据：Qwen3-30B-A3B-Instruct-2507 初始 policy, n=8, temp=1.0, 预算 8192。
# Hope may stage this file outside the checkout.
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}

cd "${VERL_DIR}/scripts/hope"


########## Data Path & Config Path ##########
export VERL_CONFIG_PATH="${VERL_DIR}/verl/trainer/config"
export VERL_CONFIG_NAME=ppo_megatron_trainer.yaml
# Use the built-in data_source-based math reward and the single-turn agent.
export CUSTOM_REWARD_FUNCTION_PATH=""
# 过滤后训练集（16189 题，去 1728 道 8/8 饱和题）
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/dapo_filter/dapo-17k_filtered_no8of8.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/merged_test_dataset.parquet"}
export MODEL_NAME="qwen35_35b_a3b"
export MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"
export DIST_CKPT_PATH=""


########## Exp name settings ##########
export RUN_PREFIX=math_grpo_no_kl_separate_async
export WANDB_TAGS="qwen35_35b_a3b,dapo-17k_filtered_no8of8,grpo_no_kl,separate_async,moe_metrics"


########## Metric observation ##########
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true
# Independent module lists; [] disables one family. No attention metrics by default.
export PARAMETER_METRICS_INTERVAL=1
export PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export GRADIENT_METRICS_INCLUDE=${GRADIENT_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export HIDDEN_STATE_METRICS_INTERVAL=${HIDDEN_STATE_METRICS_INTERVAL:-${PARAMETER_METRICS_INTERVAL}}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}


########## Algorithm ##########
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=vanilla
export USE_KL_IN_REWARD=false
export KL_COEF=0
export KL_LOSS_COEF=0
export ENABLE_REGRET_IS=false
export ENABLE_RSPO=false
export USE_KL_LOSS=false

export ROLLOUT_IS=token
export ROLLOUT_IS_THRESHOLD=2.0
export ROLLOUT_IS_BATCH_NORMALIZE=false
export BYPASS_MODE=false


########## Rollout ##########
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
export MAX_RESPONSE_LENGTH=$((1024 * 16))
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-16}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-4}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}
export ROLLOUT_N=8
export FILTER_GROUPS_ENABLE=true


########## Training ##########
export TRAINER_MODE=separate_async
export ACTOR_NNODES=${ACTOR_NNODES:-1}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
# Keep the existing 500-step diagnostic run without validation.
export TOTAL_TRAINING_STEPS=500
export VAL_BEFORE_TRAIN=false
export TEST_FREQ=-1
export ACTOR_TP=1
export ACTOR_PP=1
export ACTOR_CP=8
export ACTOR_EP=8
export ACTOR_ETP=1
export ROLLOUT_TP=8
export ROLLOUT_DP=1
export ROLLOUT_EP=8
# Keep the total dynamic batch token budget constant under context parallelism.
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((( (MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * ${PPO_MICRO_BATCH_SIZE_PER_GPU:-1} + ACTOR_CP - 1) / ACTOR_CP))}

# The template logs its environment; math does not need the sandbox key.

unset E2B_API_KEY

# Fixed configs plus explicit runtime overrides; no generated YAML.
# Default allocation: 2 nodes total, actor=1x8 and standalone rollout=1x8.
# Submit from scripts/hope: bash run.sh math/qwen35_grpo.sh 2
if (( PPO_MINI_BATCH_SIZE <= 0 || TRAIN_BATCH_SIZE < PPO_MINI_BATCH_SIZE || TRAIN_BATCH_SIZE % PPO_MINI_BATCH_SIZE != 0 )); then
    echo "TRAIN_BATCH_SIZE must be a positive multiple of PPO_MINI_BATCH_SIZE" >&2
    exit 1
fi

bash qwen3_30a3b_template.sh  "$@"
