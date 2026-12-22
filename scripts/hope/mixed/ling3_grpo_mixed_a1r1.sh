#!/usr/bin/env bash
# Ling-3.0-tiny: V1 separate async GRPO, one actor node and one rollout node.
# From scripts/hope: ./run_afo mixed/ling3_grpo_mixed_a1r1.sh 2
set -euo pipefail

########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export MODEL_PATH=${MODEL_PATH:-"${VERL_DIR}/models/inclusionAI/Ling-3.0-tiny"}
export MODEL_NAME=ling3_tiny
export DIST_CKPT_PATH=""
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export TRUST_REMOTE_CODE=true VERL_ISOLATE_TRITON_CACHE=1

########## Data ##########
# DAPO math, single-turn CodeContests, ALFWorld and TMax/ME2B.
export TMAX_TRAIN_REPEAT=${TMAX_TRAIN_REPEAT:-1}
# Ling uses <arg_key>/<arg_value> for bash arguments.
export ROLLOUT_TOOL_FORMAT=glm

########## Experiment ##########
export RUN_PREFIX=ling3_mixed_grpo_a1r1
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
export ROLLOUT_TP=1 ROLLOUT_DP=1 ROLLOUT_EP=1

########## Training ##########
export TRAINER_MODE=separate_async
export ACTOR_NNODES=1 ROLLOUT_NNODES=1
export HYBRID_ROLLOUT_ENABLE_SWITCH=false
export ACTOR_TP=1 ACTOR_PP=1 ACTOR_CP=4 ACTOR_EP=8 ACTOR_ETP=1
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
export PARAMETER_SYNC_STEP=${PARAMETER_SYNC_STEP:-4}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP))}
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$(((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + ACTOR_CP - 1) / ACTOR_CP))}
export MAX_OFF_POLICY_THRESHOLD=${MAX_OFF_POLICY_THRESHOLD:-10}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export VAL_BEFORE_TRAIN=false TEST_FREQ=${TEST_FREQ:-15}

cd "${VERL_DIR}/scripts/hope"
source mixed/mixed_data.bash
check=()
if [[ ${1:-} == --check ]]; then
    check=(--check)
    shift
fi
exec bash qwen3_30a3b_template.sh "${check[@]}" "${EXTRA[@]}" "$@"
