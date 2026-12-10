#!/usr/bin/env bash
# Ling-3.0-tiny: fully async CodeContests GRPO with Megatron, vLLM and R3 replay.
# Submit from scripts/hope: bash run.sh code_contests/ling3_grpo_codecontests_R3.sh 2
# First validate the environment/checkpoint: bash code_contests/ling3_grpo_codecontests_R3.sh --check
set -euo pipefail


########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export MODEL_PATH=${MODEL_PATH:-"${VERL_DIR}/models/inclusionAI/Ling-3.0-tiny"}
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_ISOLATE_TRITON_CACHE=1
export TRUST_REMOTE_CODE=true VERL_ISOLATE_TRITON_CACHE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCH_NCCL_AVOID_RECORD_STREAMS=1


########## Data ##########
export CUSTOM_REWARD_FUNCTION_PATH="${VERL_DIR}/examples/codecontests/local_reward.py"
# Filtered CodeContests data with custom checker support.
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/codecontests_checkers_filtered/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH-"${VERL_DIR}/data/codecontests_checkers_filtered/valid.parquet"}
export MODEL_NAME=ling3_tiny
export DIST_CKPT_PATH=""
export TRUST_REMOTE_CODE=True


########## Exp name settings ##########
export MODEL_NAME=ling3_tiny
export RUN_PREFIX=ling3_codecontests_grpo
export WANDB_TAGS="ling3_tiny,codecontests,grpo_no_kl,separate_async"



########## Algorithm ##########
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=vanilla
export BYPASS_MODE=false
export USE_KL_IN_REWARD=false
export USE_KL_LOSS=false
export ROUTING_REPLAY_MODE=disabled
export KL_COEF=0
export KL_LOSS_COEF=0
export ENABLE_REGRET_IS=false
export ENABLE_RSPO=false

export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true
# Independent module lists; [] disables one family. No attention metrics by default.
export PARAMETER_METRICS_INTERVAL=1
export PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export GRADIENT_METRICS_INCLUDE=${GRADIENT_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
# export UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export HIDDEN_STATE_METRICS_INTERVAL=${HIDDEN_STATE_METRICS_INTERVAL:-${PARAMETER_METRICS_INTERVAL}}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}


########## Rollout ##########
export ENABLE_THINKING=false
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export ROLLOUT_N=${ROLLOUT_N:-16}
export FILTER_GROUPS_ENABLE=true
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}
export ROLLOUT_TP=1 ROLLOUT_DP=1 ROLLOUT_EP=1
export CONCURRENT_SAMPLES_PER_REPLICA=${CONCURRENT_SAMPLES_PER_REPLICA:-16}


########## Training ##########
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export TRAINER_MODE=separate_async
export HYBRID_ROLLOUT_ENABLE_SWITCH=false
export ACTOR_NNODES=1 ROLLOUT_NNODES=1
export ACTOR_TP=1
export ACTOR_PP=1
export ACTOR_CP=4
export ACTOR_EP=8
export ACTOR_ETP=1
export ROLLOUT_TP=1
export ROLLOUT_DP=1
export ROLLOUT_EP=1
export VAL_BEFORE_TRAIN=false TEST_FREQ=10 SAVE_FREQ=10
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-5120}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
export PARAMETER_SYNC_STEP=4
# export STALENESS_THRESHOLD=10
export MAX_OFF_POLICY_THRESHOLD=10
# export LOGPROB_DECOMPOSITION_INTERVAL=1
# export TOTAL_SYNC_CYCLES=${TOTAL_SYNC_CYCLES:-100}
# V1 counts one global step per weight-sync cycle: 4 x 8 prompts by default.
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP))}
export TOTAL_TRAINING_STEPS=500

########## CodeContests ##########
# Local reward workers use the existing node-wide execution limit.
export CODECONTESTS_LOCAL_CONCURRENCY=64
export CODECONTESTS_TESTLIB=${CODECONTESTS_TESTLIB:-"${VERL_DIR}/data/codecontestsplus_runtime/testlib.h"}

if [[ ! -f "${CODECONTESTS_TESTLIB}" ]]; then
    echo "Missing testlib.h; run python -m examples.bytedance_codecontests.setup_testlib" >&2
    exit 1
fi
command -v "${CXX:-g++}" >/dev/null

unset E2B_API_KEY
if (( PPO_MINI_BATCH_SIZE <= 0 || TRAIN_BATCH_SIZE < PPO_MINI_BATCH_SIZE || TRAIN_BATCH_SIZE % PPO_MINI_BATCH_SIZE )); then
    echo "TRAIN_BATCH_SIZE must be a positive multiple of PPO_MINI_BATCH_SIZE" >&2
    exit 1
fi

# One reward worker per node queues excess evaluations in its Python thread pool.
# Use multi-sender broadcast with per-bucket GPU completion fences.
bash "${VERL_DIR}/scripts/hope/qwen3_30a3b_template.sh" \
    '++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.multi_sender=true' "$@"
