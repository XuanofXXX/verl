#!/usr/bin/env bash
set -euo pipefail

# Hope stages this file outside the checkout; use the same shared checkout as the template.
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export TMAX_DATA_DIR=${TMAX_DATA_DIR:-${VERL_DIR}/data/tmax_me2b/subset100}
export TMAX_AGENT_CONFIG=${TMAX_DATA_DIR}/agent_loop.yaml
export PYTHONPATH="${VERL_DIR}:${VERL_DIR}/benchmark${PYTHONPATH:+:${PYTHONPATH}}"
export RUN_PREFIX=${RUN_PREFIX:-tmax_me2b}
export WANDB_TAGS="tmax,cispo"

export MODEL_NAME="qwen35_35b_a3b"
export MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"
# Load HF weights through Megatron Bridge, not the template's Qwen3 checkpoint.
export DIST_CKPT_PATH=""
export VERL_CONFIG_PATH="${TMAX_DATA_DIR}"
export VERL_CONFIG_NAME=trainer.yaml
export RUNTIME_ENV="${TMAX_DATA_DIR}/runtime_env.yaml"
export TRAIN_DATA_PATH="${TMAX_DATA_DIR}/train.parquet"
export TEST_DATA_PATH="${TMAX_DATA_DIR}/valid.parquet"
export CUSTOM_REWARD_FUNCTION_PATH=""
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=cispo
export USE_KL_IN_REWARD=false
export KL_COEF=0.0
export KL_LOSS_COEF=0.0
# CISPO clamps ratio to [1 - low, 1 + high]: [0, 5] disables lower clipping.
export CLIP_RATIO_LOW=1.0
export CLIP_RATIO_HIGH=4.0
export ROUTING_REPLAY_MODE=${ROUTING_REPLAY_MODE:-disabled}
export ENABLE_ROLLOUT_ROUTING_REPLAY=${ENABLE_ROLLOUT_ROUTING_REPLAY:-true}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}

export MAX_RESPONSE_LENGTH=$((1024 * 40))
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-2}

export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true

export ROLLOUT_N=32
export ACTOR_TP=1
export ACTOR_PP=2
export ACTOR_CP=8
export ACTOR_EP=8
export ACTOR_ETP=1
export ROLLOUT_TP=8
export ROLLOUT_DP=1
export ROLLOUT_EP=8

export FILTER_GROUPS_ENABLE=true
export USE_KL_LOSS=false

export TMAX_COMMAND_TIMEOUT=${TMAX_COMMAND_TIMEOUT:-180}
export TMAX_EPISODE_TIMEOUT=${TMAX_EPISODE_TIMEOUT:-1200}
export TMAX_VERIFIER_TIMEOUT=${TMAX_VERIFIER_TIMEOUT:-600}
# Optional override; the template defaults trial logs to LOG_DIR.
TMAX_LOG_DIR=${TMAX_LOG_DIR:-}

# Keep the total dynamic batch token budget constant under context parallelism.
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((( (MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * ${PPO_MICRO_BATCH_SIZE_PER_GPU:-1} + ACTOR_CP - 1) / ACTOR_CP))}

# The shared template logs env. Only the isolated Harbor child reads the key file.
unset E2B_API_KEY

cd "${VERL_DIR}"
"${VERL_DIR}/.venv/bin/python" -m examples.tmax.configure_me2b \
    --preflight "${TMAX_AGENT_CONFIG}" --train-batch-size "${TRAIN_BATCH_SIZE}"
if [[ ${PREFLIGHT_ONLY:-0} == 1 ]]; then
    exit 0
fi

# Fixed configs plus explicit runtime overrides; no generated YAML.
EXTRA=(
    "data.train_files='${TRAIN_DATA_PATH}'"
    "data.val_files=['${TEST_DATA_PATH}']"
    "actor_rollout_ref.rollout.agent.agent_loop_config_path='${TMAX_AGENT_CONFIG}'"
    "tmax.sandbox.command_timeout=${TMAX_COMMAND_TIMEOUT}"
    "tmax.sandbox.episode_timeout=${TMAX_EPISODE_TIMEOUT}"
    "tmax.sandbox.verifier_timeout_override=${TMAX_VERIFIER_TIMEOUT}"
)

if [[ -n "${TMAX_LOG_DIR}" ]]; then
    EXTRA+=("tmax.sandbox.log_dir='${TMAX_LOG_DIR}'")
fi
cd "${VERL_DIR}/scripts/hope"
bash qwen3_30a3b_template.sh "${EXTRA[@]}" "$@"
