#!/usr/bin/env bash
# Ling-3.0-tiny: V1 Megatron actor + standalone vLLM, ALFWorld GRPO.
# Submit from scripts/hope: bash run.sh alfworld/ling3_grpo_alfworld_R3_rollout8_naive16.sh
# First validate: bash alfworld/ling3_grpo_alfworld_R3_rollout8_naive16.sh --check
set -euo pipefail


########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export MODEL_PATH=${MODEL_PATH:-"${VERL_DIR}/models/inclusionAI/Ling-3.0-tiny"}
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_ISOLATE_TRITON_CACHE=1

if [[ ${1:-} == --check ]]; then
    exec "${VERL_DIR}/.venv/bin/python" -m verl.models.ling3.checkpoint --model "${MODEL_PATH}" --bridge
fi
cd "${VERL_DIR}/scripts/hope"


########## Data Path & Config Path ##########
export VERL_CONFIG_PATH="${VERL_DIR}/verl/trainer/config"
export VERL_CONFIG_NAME=ppo_alfworld_trainer.yaml
export CUSTOM_REWARD_FUNCTION_PATH=""
# Shared absolute game paths are stored in these Parquet files.
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/alfworld/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH-"${VERL_DIR}/data/alfworld/valid_seen.parquet,${VERL_DIR}/data/alfworld/valid_unseen.parquet"}
export MODEL_NAME=ling3_tiny
export DIST_CKPT_PATH=""
export TRUST_REMOTE_CODE=True


########## Exp name settings ##########
export RUN_PREFIX=ling3_alfworld_grpo_R3_rollout8_naive16
export WANDB_TAGS="ling3_tiny,alfworld,grpo_no_kl,sync,R3,rollout8_naive16"


########## Metric observation ##########
# Zero-based HF logical layers (24 for Ling tiny; layer 0 is dense).
# Layers 0-7 follow rollout routes; layers 8-23 use the actor's native router.
export R3_ROLLOUT_LAYERS='[0,1,2,3,4,5,6,7]'
export R3_NAIVE_LAYERS='[8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23]'
export ROUTING_REPLAY_MODE=R3
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=false
# Hybrid routing updates use rollout log probs as the PPO anchor, with no
# old-policy inference or post-update native/replay diagnostic forwards.
export LOGPROB_DECOMPOSITION_INTERVAL=0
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
export USE_KL_LOSS=false
export KL_COEF=0
export KL_LOSS_COEF=0
export ENABLE_REGRET_IS=false
export ENABLE_RSPO=false


########## Rollout ##########
# ALFWorld requires a single action per turn; disable reasoning.
export ENABLE_THINKING=false
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
# Includes generated actions and intervening observations; default agent: 50 turns, 128 tokens/action.
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
export ROLLOUT_N=${ROLLOUT_N:-16}
export FILTER_GROUPS_ENABLE=true
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}


########## Training ##########
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export VAL_BEFORE_TRAIN=false
export TEST_FREQ=${TEST_FREQ:-15}
export TRAINER_MODE=sync
export ACTOR_TP=2
export ACTOR_PP=1
export ACTOR_CP=8
export ACTOR_EP=8
export ACTOR_ETP=1
export ROLLOUT_TP=1
export ROLLOUT_DP=1
export ROLLOUT_EP=1
export PPO_MAX_TOKEN_LEN_PER_GPU=8192

unset E2B_API_KEY
if (( PPO_MINI_BATCH_SIZE <= 0 || TRAIN_BATCH_SIZE < PPO_MINI_BATCH_SIZE || TRAIN_BATCH_SIZE % PPO_MINI_BATCH_SIZE )); then
    echo "TRAIN_BATCH_SIZE must be a positive multiple of PPO_MINI_BATCH_SIZE" >&2
    exit 1
fi

bash qwen3_30a3b_template.sh \
    "actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval=${LOGPROB_DECOMPOSITION_INTERVAL}" \
    "actor_rollout_ref.actor.megatron.router_replay.rollout_layers=${R3_ROLLOUT_LAYERS}" \
    "actor_rollout_ref.actor.megatron.router_replay.naive_layers=${R3_NAIVE_LAYERS}" \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    "$@"
