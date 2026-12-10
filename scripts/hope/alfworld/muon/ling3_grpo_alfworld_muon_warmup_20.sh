#!/usr/bin/env bash
# Ling-3.0-tiny: V1 Megatron actor + standalone vLLM, ALFWorld GRPO.
# Submit from scripts/hope: bash run.sh alfworld/ling3_grpo_alfworld_muon.sh
# First validate: bash alfworld/ling3_grpo_alfworld_muon.sh --check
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
export RUN_PREFIX=ling3_alfworld_grpo_muon_warmup20_2e6
export WANDB_TAGS="ling3_tiny,alfworld,grpo_no_kl,sync,no_routing_replay,muon"


########## Metric observation ##########
# Native routing for both actor and rollout; no router replay or route diagnostics.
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
export USE_KL_LOSS=false
export KL_COEF=0
export KL_LOSS_COEF=0
export ENABLE_REGRET_IS=false
export ENABLE_RSPO=false
export BYPASS_MODE=false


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
# Leave GPU headroom for the colocated Muon actor and MLA prefill activations.
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.70}


########## Optimizer ##########
export ACTOR_OPTIMIZER=muon
export USE_LAYER_WISE_DISTRIBUTED_OPTIMIZER=true
export MUON_MATCH_ADAMW_UPDATE_RMS=true
export MUON_SCALE_MODE=spectral
export MUON_MOMENTUM=0.95
export MUON_NESTEROV=false
export MUON_NUM_NS_STEPS=5
export MUON_COEFFICIENT_TYPE=quintic
export MUON_SCALAR_OPTIMIZER=adam
export MUON_SPLIT_QKV=false
# Keep the Adam baseline LR; derive the Muon extra scale from Adam beta1
# (sqrt((1-beta1)/(1+beta1)), about 0.2294 at beta1=0.9).
# This is an analytic scale match, not a guarantee of identical update norms.
export ACTOR_LR=${ACTOR_LR:-1e-6}
# Disable standard fused-QKV splitting below: Ling has hybrid KDA/MLA projections.
# Full-matrix Newton-Schulz across TP shards; EP/PP ownership is unchanged.
export MUON_TP_MODE=${MUON_TP_MODE:-duplicated}


########## Training ##########
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export LR_WARMUP_STEPS_RATIO=0.04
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
export CONCURRENT_SAMPLES_PER_REPLICA=4
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}

unset E2B_API_KEY
if (( PPO_MINI_BATCH_SIZE <= 0 || TRAIN_BATCH_SIZE < PPO_MINI_BATCH_SIZE || TRAIN_BATCH_SIZE % PPO_MINI_BATCH_SIZE )); then
    echo "TRAIN_BATCH_SIZE must be a positive multiple of PPO_MINI_BATCH_SIZE" >&2
    exit 1
fi

bash qwen3_30a3b_template.sh "$@"
