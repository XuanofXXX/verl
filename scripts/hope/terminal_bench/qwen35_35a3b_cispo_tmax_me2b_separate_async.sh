#!/usr/bin/env bash
set -euo pipefail


########## Data Path & Config Path ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export TMAX_DATA_DIR=${TMAX_DATA_DIR:-${VERL_DIR}/data/tmax_me2b/subset100}
export TMAX_AGENT_CONFIG=${TMAX_DATA_DIR}/agent_loop.yaml
export PYTHONPATH="${VERL_DIR}:${VERL_DIR}/benchmark${PYTHONPATH:+:${PYTHONPATH}}"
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


########## Exp name settings ##########
export RUN_PREFIX=${RUN_PREFIX:-tmax_me2b_separate}
export WANDB_TAGS="tmax,cispo,separate_async"


########## Metric ovservation ##########
export PARAMETER_METRICS_INTERVAL=1
export PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export GRADIENT_METRICS_INCLUDE=${GRADIENT_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export HIDDEN_STATE_METRICS_INTERVAL=${HIDDEN_STATE_METRICS_INTERVAL:-${PARAMETER_METRICS_INTERVAL}}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true


########## Algorithm ##########
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=cispo
export USE_KL_IN_REWARD=false
export USE_KL_LOSS=false
export KL_COEF=0.0
export KL_LOSS_COEF=0.0
# CISPO clamps ratio to [1 - low, 1 + high]: [0, 5] disables lower clipping.
export CLIP_RATIO_LOW=1.0
export CLIP_RATIO_HIGH=4.0


########## Rollout ##########
export ROLLOUT_N=32
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
export MAX_RESPONSE_LENGTH=$((1024 * 40))
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-8}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-2}
export FILTER_GROUPS_ENABLE=true
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}

########## Training ##########
export TRAINER_MODE=separate_async
# Bound the initial validation run; preserve the existing batch and sampling settings.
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
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((( (MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * ${PPO_MICRO_BATCH_SIZE_PER_GPU:-1} + ACTOR_CP - 1) / ACTOR_CP))}


########## Tmax ##########
export TMAX_COMMAND_TIMEOUT=${TMAX_COMMAND_TIMEOUT:-180}
export TMAX_EPISODE_TIMEOUT=${TMAX_EPISODE_TIMEOUT:-1200}
export TMAX_VERIFIER_TIMEOUT=${TMAX_VERIFIER_TIMEOUT:-600}
# Optional override; the template defaults trial logs to LOG_DIR.
TMAX_LOG_DIR=${TMAX_LOG_DIR:-}

# Keep the total dynamic batch token budget constant under context parallelism.
# The shared template logs env. Only the isolated Harbor child reads the key file.
unset E2B_API_KEY

cd "${VERL_DIR}"
"${VERL_DIR}/.venv/bin/python" -m examples.tmax.configure_me2b \
    --preflight "${TMAX_AGENT_CONFIG}" --train-batch-size "${TRAIN_BATCH_SIZE}"
if [[ ${PREFLIGHT_ONLY:-0} == 1 ]]; then
    exit 0
fi

# Fixed configs plus explicit runtime overrides; no generated YAML.
# The launcher still starts a two-node Ray cluster. Only the training resource pool
# is reduced to one node; a second, standalone pool owns the rollout GPUs.
if (( TRAIN_BATCH_SIZE % PPO_MINI_BATCH_SIZE != 0 )); then
    echo "TRAIN_BATCH_SIZE must be divisible by PPO_MINI_BATCH_SIZE" >&2
    exit 1
fi
PARAMETER_SYNC_STEP=$((TRAIN_BATCH_SIZE / PPO_MINI_BATCH_SIZE))
echo "separate_async: actor=1x8 rollout=1x8 hybrid=false sync_step=${PARAMETER_SYNC_STEP}"


########## EXTRA ##########
EXTRA=(
    "trainer.nnodes=1"
    "trainer.n_gpus_per_node=8"
    "actor_rollout_ref.hybrid_engine=false"
    "actor_rollout_ref.rollout.nnodes=1"
    "actor_rollout_ref.rollout.n_gpus_per_node=8"
    "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl"
    "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512"
    "actor_rollout_ref.rollout.standalone_gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}"
    "trainer.v1.separate_async.hybrid_rollout.enable_switch=false"
    "trainer.v1.separate_async.parameter_sync_step=${PARAMETER_SYNC_STEP}"
    "++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform"
    "++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1"
    "critic.megatron.override_transformer_config.recompute_method=uniform"
    "critic.megatron.override_transformer_config.recompute_num_layers=1"
    "+actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=true"
    "trainer.save_freq=-1"
    "trainer.resume_mode=disable"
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
