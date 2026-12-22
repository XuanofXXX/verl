#!/usr/bin/env bash
# Qwen3.5-35B-A3B: V1 separate async GRPO, one actor node and one rollout node.
# From scripts/hope: ./run_afo mixed/qwen35_grpo_mixed_a1r1.sh 2
set -euo pipefail

########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export MODEL_PATH=${MODEL_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"}
export MODEL_NAME=qwen35_35b_a3b
export DIST_CKPT_PATH=""
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TRUST_REMOTE_CODE=true VERL_ISOLATE_TRITON_CACHE=1

########## Data ##########
# DAPO math, single-turn CodeContests, ALFWorld and TMax/ME2B.
export TMAX_TRAIN_REPEAT=${TMAX_TRAIN_REPEAT:-1}
# Qwen3.5 uses <function=...>/<parameter=...> for bash calls.
export ROLLOUT_TOOL_FORMAT=qwen3_coder

########## Experiment ##########
export RUN_PREFIX=qwen35_mixed_grpo_a1r1
export WANDB_TAGS="${MODEL_NAME},mixed,math,codecontests,alfworld,tmax,grpo_no_kl,separate_async"

########## Metric observation ##########
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true
export PARAMETER_METRICS_INTERVAL=1
export PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export GRADIENT_METRICS_INCLUDE=${GRADIENT_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}

########## Algorithm ##########
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=vanilla BYPASS_MODE=false
export USE_KL_IN_REWARD=false USE_KL_LOSS=false KL_COEF=0 KL_LOSS_COEF=0
export ENABLE_REGRET_IS=false ENABLE_RSPO=false
export FILTER_GROUPS_ENABLE=true

########## Rollout ##########
export ENABLE_THINKING=false
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export ROLLOUT_N=${ROLLOUT_N:-16}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}
export ROLLOUT_TP=4 ROLLOUT_DP=2 ROLLOUT_EP=8

########## Training ##########
export TRAINER_MODE=separate_async
export ACTOR_NNODES=2
export ROLLOUT_NNODES=2
export HYBRID_ROLLOUT_ENABLE_SWITCH=false
export ACTOR_TP=1 
export ACTOR_PP=2 
export ACTOR_CP=8 ACTOR_EP=8 ACTOR_ETP=1
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
export PARAMETER_SYNC_STEP=${PARAMETER_SYNC_STEP:-4}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP))}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$(((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + ACTOR_CP - 1) / ACTOR_CP))}
export MAX_OFF_POLICY_THRESHOLD=${MAX_OFF_POLICY_THRESHOLD:-10}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export VAL_BEFORE_TRAIN=false 
export TEST_FREQ=${TEST_FREQ:-15}
export SAVE_FREQ=${SAVE_FREQ:-15}

cd "${VERL_DIR}/scripts/hope"
source mixed/mixed_data.bash
check=()
if [[ ${1:-} == --check ]]; then
    check=(--check)
    shift
fi
exec bash qwen3_30a3b_template.sh "${check[@]}" "${EXTRA[@]}" "$@"
