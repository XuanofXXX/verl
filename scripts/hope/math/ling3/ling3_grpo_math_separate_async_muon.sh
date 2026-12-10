#!/usr/bin/env bash
# Ling-3.0-tiny: V1 separate async math GRPO, one actor node and one rollout node.
# Submit: scripts/hope/run_afo math/ling3_grpo_math_separate_async_muon.sh 2
set -euo pipefail

########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export MODEL_PATH=${MODEL_PATH:-"${VERL_DIR}/models/inclusionAI/Ling-3.0-tiny"}
export MODEL_NAME=ling3_tiny
export DIST_CKPT_PATH=""
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export TRUST_REMOTE_CODE=true VERL_ISOLATE_TRITON_CACHE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCH_NCCL_AVOID_RECORD_STREAMS=1

########## Data ##########
data_dir="${VERL_DIR}/../../../chenxinzhu/math_datasets"
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"$data_dir/dapo-17k.parquet"}
math_test_dir="${VERL_DIR}/data/math"
export TEST_DATA_PATH=${TEST_DATA_PATH:-"${math_test_dir}/aime24.parquet+${math_test_dir}/aime25.parquet+${math_test_dir}/aime26.parquet"}

########## Experiment ##########
export RUN_PREFIX=ling3_math_grpo_separate_async_muon
export WANDB_PREFLIGHT=${WANDB_PREFLIGHT:-0}
export WANDB_TAGS="ling3_tiny,math,grpo_no_kl,separate_async,R3,muon"

########## Algorithm ##########
export ADV_ESTIMATOR=grpo 
export POLICY_LOSS_MODE=vanilla
export BYPASS_MODE=false
export USE_KL_IN_REWARD=false 
export USE_KL_LOSS=false 
export FILTER_GROUPS_ENABLE=true
export ROUTING_REPLAY_MODE=R3

export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_ROUTER_LOGIT_METRICS=${ENABLE_ROUTER_LOGIT_METRICS:-false}
export ENABLE_POLICY_ROUTER_DRIFT=true
# Independent module lists; [] disables one family. No attention metrics by default.
# export PARAMETER_METRICS_INTERVAL=2
# export PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export GRADIENT_METRICS_INCLUDE=${GRADIENT_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
# export UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export HIDDEN_STATE_METRICS_INTERVAL=2
export HIDDEN_STATE_METRICS_INCLUDE='["*.mlp"]'

########## Rollout ##########
export ENABLE_THINKING=false
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
export MAX_RESPONSE_LENGTH=$((16 * 1024))
export ROLLOUT_N=16
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}
# Match the effective fully_async template overrides (independent TP=1 replicas).
export ROLLOUT_TP=1 ROLLOUT_DP=1 ROLLOUT_EP=1
export CONCURRENT_SAMPLES_PER_REPLICA=${CONCURRENT_SAMPLES_PER_REPLICA:-16}

########## Training ##########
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
export ACTOR_LR=${ACTOR_LR:-1e-6}
export MUON_TP_MODE=${MUON_TP_MODE:-duplicated}
export TRAINER_MODE=separate_async
export HYBRID_ROLLOUT_ENABLE_SWITCH=false
export ACTOR_NNODES=1 ROLLOUT_NNODES=1
export ACTOR_TP=1
export ACTOR_PP=1
export ACTOR_CP=4
export ACTOR_EP=8
export VAL_BEFORE_TRAIN=false TEST_FREQ=10 SAVE_FREQ=10
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-5120}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}

export PARAMETER_SYNC_STEP=4
export MAX_OFF_POLICY_THRESHOLD=10


# export TOTAL_SYNC_CYCLES=${TOTAL_SYNC_CYCLES:-100}
# V1 counts one global step per weight-sync cycle: 4 x 8 prompts by default.
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP))}
export TOTAL_TRAINING_STEPS=500
if (( PPO_MINI_BATCH_SIZE <= 0 || PARAMETER_SYNC_STEP <= 0 || TRAIN_BATCH_SIZE != PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP )); then
    echo "TRAIN_BATCH_SIZE must equal PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP" >&2
    exit 1
fi

# V1 has a prompt prefetch window rather than a per-replica concurrency limit.
# Approximate the original 8 TP=1 replicas x 16 concurrent prompt groups = 128.
export LOGPROB_DECOMPOSITION_INTERVAL=1

EXTRA=(
    # Use multi-sender broadcast with per-bucket GPU completion fences.
    '++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.multi_sender=true'
    "data.gen_batch_size=1"
    "trainer.v1.sampler.max_off_policy_threshold=${MAX_OFF_POLICY_THRESHOLD}"
    "actor_rollout_ref.model.use_fused_kernels=false"
    '+actor_rollout_ref.actor.use_rollout_log_probs=${algorithm.rollout_correction.bypass_mode}'
    "actor_rollout_ref.rollout.val_kwargs.n=1"
    "trainer.resume_mode=disable"
    "actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval=${LOGPROB_DECOMPOSITION_INTERVAL}"
)
# Keep --check as the template's first argument when doing a config-only check.
if [[ ${1:-} == --check ]]; then
    shift
    bash "${VERL_DIR}/scripts/hope/qwen3_30a3b_template.sh" --check "${EXTRA[@]}" "$@"
else
    bash "${VERL_DIR}/scripts/hope/qwen3_30a3b_template.sh" "${EXTRA[@]}" "$@"
fi
