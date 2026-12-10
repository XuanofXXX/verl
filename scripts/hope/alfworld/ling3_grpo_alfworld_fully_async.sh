#!/usr/bin/env bash
# Ling-3.0-tiny: Megatron actor + standalone vLLM, fully async ALFWorld GRPO.
# Submit from scripts/hope: ./run_afo alfworld/ling3_grpo_alfworld_fully_async.sh 2
# First validate: bash alfworld/ling3_grpo_alfworld_fully_async.sh --check
set -euo pipefail


########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export MODEL_PATH=${MODEL_PATH:-"${VERL_DIR}/models/inclusionAI/Ling-3.0-tiny"}
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export VERL_ISOLATE_TRITON_CACHE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1


########## Data Path & Config Path ##########
# Shared absolute game paths are stored in these Parquet files.
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/alfworld/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH:-"${VERL_DIR}/data/alfworld/valid_seen.parquet,${VERL_DIR}/data/alfworld/valid_unseen.parquet"}
export MODEL_NAME=ling3_tiny
export DIST_CKPT_PATH=""
export TRUST_REMOTE_CODE=true


########## Exp name settings ##########
export RUN_PREFIX=${RUN_PREFIX:-ling3_alfworld_grpo_fully_async}
export WANDB_MODE=${WANDB_MODE:-offline}
export WANDB_PREFLIGHT=${WANDB_PREFLIGHT:-0}


########## Metric observation ##########
export ROUTING_REPLAY_MODE=disabled

########## Algorithm ##########
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=bypass_mode
export USE_KL_IN_REWARD=false
export USE_KL_LOSS=false


########## Rollout ##########
# ALFWorld expects one action per turn.
export ENABLE_THINKING=${ENABLE_THINKING:-false}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
# Includes generated actions and intervening observations.
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
export ROLLOUT_N=${ROLLOUT_N:-16}
export FILTER_GROUPS_ENABLE=false
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}
export CONCURRENT_SAMPLES_PER_REPLICA=${CONCURRENT_SAMPLES_PER_REPLICA:-2}


########## Training ##########
export TOTAL_SYNC_CYCLES=${TOTAL_SYNC_CYCLES:-5}
export SAVE_FREQ=-1
export TRAINER_MODE=fully_async
export ACTOR_NNODES=1
export ROLLOUT_NNODES=1
export ACTOR_TP=1
export ACTOR_PP=${ACTOR_PP:-1}
export ACTOR_CP=${ACTOR_CP:-4}
export ACTOR_EP=${ACTOR_EP:-8}
export ACTOR_ETP=${ACTOR_ETP:-1}
export ROLLOUT_TP=1
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}
export PARAMETER_SYNC_STEP=${PARAMETER_SYNC_STEP:-4}
export STALENESS_THRESHOLD=${STALENESS_THRESHOLD:--1}


########## Validation ##########
export VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}
# Validate at the last weight sync by default. TEST_FREQ=-1 disables periodic validation.
export TEST_FREQ=${TEST_FREQ:-$TOTAL_SYNC_CYCLES}
validation_args=()
if [ "$TEST_FREQ" -gt 0 ] || [[ ${VAL_BEFORE_TRAIN,,} == true ]]; then
    validation_args=(
        '+trainer.validation_pass_at_ks=[4,8]'
        data.val_batch_size=32
        actor_rollout_ref.rollout.val_kwargs.n=8
        actor_rollout_ref.rollout.val_kwargs.do_sample=true
        actor_rollout_ref.rollout.val_kwargs.temperature=0.6
        actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    )
fi


########## Launch ##########
launch=(bash "${VERL_DIR}/scripts/hope/qwen3_30a3b_template.sh")
check_mode=false
if [[ ${1:-} == --check ]]; then
    check_mode=true
    launch+=(--check)
    shift
fi
launch+=(
    "${validation_args[@]}" "$@"
    actor_rollout_ref.rollout.agent.default_agent_loop=alfworld
    "actor_rollout_ref.rollout.agent.agent_loop_config_path=${VERL_DIR}/examples/alfworld/agent_loop.yaml"
    actor_rollout_ref.rollout.multi_turn.enable=true
)

if [[ $check_mode == true || -z ${AFO_APPID:-} || -z ${GPU_UTIL_INTERVAL_SECONDS:-} ]]; then
    exec "${launch[@]}"
fi

# Record per-GPU utilization on both HOPE workers without enabling kernel profiling.
gpu_log_dir="${VERL_OUTPUT_DIR:-${VERL_DIR}/output}/gpu_util/${AFO_APPID}"
mkdir -p "$gpu_log_dir"
TZ=Asia/Shanghai nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used \
    --format=csv,nounits --loop="$GPU_UTIL_INTERVAL_SECONDS" \
    > "$gpu_log_dir/$(hostname).csv" 2> "$gpu_log_dir/$(hostname).err" &
gpu_sampler_pid=$!
trap 'kill "$gpu_sampler_pid" 2>/dev/null || true; wait "$gpu_sampler_pid" 2>/dev/null || true' EXIT
"${launch[@]}"
