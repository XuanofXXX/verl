#!/usr/bin/env bash
set -euo pipefail


########## Environment & Model ##########
# Hope may stage this file outside the checkout.
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_ISOLATE_TRITON_CACHE=1

# Try node-local compilation caches and log whether Python keeps these paths.
QWEN35_RUNTIME_CACHE_ROOT=$(mktemp -d "/tmp/verl-qwen35-cache-${UID}-XXXXXXXX")
export TRITON_CACHE_DIR="${QWEN35_RUNTIME_CACHE_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${QWEN35_RUNTIME_CACHE_ROOT}/torchinductor"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"
echo "[runtime-cache requested] TRITON_CACHE_DIR=${TRITON_CACHE_DIR}"
echo "[runtime-cache requested] TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR}"
"${VERL_DIR}/.venv/bin/python" -c 'import os; print("[runtime-cache effective] TRITON_CACHE_DIR=" + os.environ.get("TRITON_CACHE_DIR", "")); print("[runtime-cache effective] TORCHINDUCTOR_CACHE_DIR=" + os.environ.get("TORCHINDUCTOR_CACHE_DIR", ""))'
unset QWEN35_RUNTIME_CACHE_ROOT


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
export RUN_PREFIX=alf_grpo_score_centering_freeze_shared_expert
export WANDB_TAGS="qwen35_35b_a3b,alfworld,grpo_no_kl,sync,score_centering,freeze_shared_expert"


########## Metric observation ##########
# Collect rollout routes for diagnostics; actor replay is disabled below.
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true
export PARAMETER_METRICS_INTERVAL=1
export PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export GRADIENT_METRICS_INCLUDE=${GRADIENT_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export HIDDEN_STATE_METRICS_INTERVAL=${HIDDEN_STATE_METRICS_INTERVAL:-${PARAMETER_METRICS_INTERVAL}}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}

########## Algorithm ##########
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=score_centering
export USE_KL_IN_REWARD=false
export USE_KL_LOSS=false
export KL_COEF=0
export KL_LOSS_COEF=0
export ENABLE_REGRET_IS=false
export ENABLE_RSPO=false


########## Rollout ##########
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
# Includes actions and intervening observations over the whole episode.
# The existing agent config allows 50 actions, with 128 generated tokens each.
export MAX_RESPONSE_LENGTH=$((1024 * 16))
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.65}
export ROLLOUT_N=${ROLLOUT_N:-32}
export FILTER_GROUPS_ENABLE=true


########## Training ##########
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}
export TEST_FREQ=15

# export TRAINER_MODE=separate_async
# export ACTOR_NNODES=2
# export ROLLOUT_NNODES=1
export TRAINER_MODE=sync
export ACTOR_TP=1
export ACTOR_PP=2
export ACTOR_CP=8
export ACTOR_EP=8
export ACTOR_ETP=1
export ROLLOUT_TP=8
export ROLLOUT_DP=1
export ROLLOUT_EP=8
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((( (MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * ${PPO_MICRO_BATCH_SIZE_PER_GPU:-1} + ACTOR_CP - 1) / ACTOR_CP))}

if (( PPO_MINI_BATCH_SIZE <= 0 || TRAIN_BATCH_SIZE < PPO_MINI_BATCH_SIZE || TRAIN_BATCH_SIZE % PPO_MINI_BATCH_SIZE != 0 )); then
    echo "TRAIN_BATCH_SIZE must be a positive multiple of PPO_MINI_BATCH_SIZE" >&2
    exit 1
fi

# Freeze all shared expert weights, including gates, before actor DDP/optimizer setup.
# Routed experts, router, and attention retain the baseline training configuration.
bash qwen3_30a3b_template.sh \
    ++actor_rollout_ref.actor.megatron.override_mcore_model_config.moe_config.freeze_shared_experts=true \
    ++actor_rollout_ref.rollout.score_centering_topk=128 \
    ++actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs=128 \
    actor_rollout_ref.model.use_fused_kernels=false \
    "$@"
