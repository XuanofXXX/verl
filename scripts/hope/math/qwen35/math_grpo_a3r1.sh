#!/usr/bin/env bash
# Qwen3.5-35B-A3B: V1 separate async math GRPO, two actor nodes and one rollout node.
set -euo pipefail

########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export MODEL_PATH=${MODEL_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"}
export MODEL_NAME=qwen35_35b_a3b
# export DIST_CKPT_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/models/Qwen3-30B-A3B-Instruct-2507-mcore"
export DIST_CKPT_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/models/Qwen3.5-35B-A3B-mcore"
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export TRUST_REMOTE_CODE=true VERL_ISOLATE_TRITON_CACHE=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TORCH_NCCL_AVOID_RECORD_STREAMS=1

########## Data ##########
data_dir="${VERL_DIR}/../../../chenxinzhu/math_datasets"
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"$data_dir/dapo-17k.parquet"}
math_test_dir="${VERL_DIR}/data/math"
export TEST_DATA_PATH=${TEST_DATA_PATH-"${math_test_dir}/aime24.parquet+${math_test_dir}/aime25.parquet+${math_test_dir}/aime26.parquet"}

########## Experiment ##########
export WANDB_PREFLIGHT=${WANDB_PREFLIGHT:-0}
export RUN_PREFIX=math_grpo_a3r1
export WANDB_TAGS="qwen35_35b_a3b,math,grpo_no_kl,separate_async"

########## Algorithm ##########
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=vanilla
export BYPASS_MODE=false
export USE_KL_IN_REWARD=false
export USE_KL_LOSS=false
export ROUTING_REPLAY_MODE=disabled

export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=false
# Independent module lists; [] disables one family. No attention metrics by default.
export PARAMETER_METRICS_INTERVAL=0
export HIDDEN_STATE_METRICS_INTERVAL=1

# export PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
# export UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}

########## Rollout ##########
export ENABLE_THINKING=true
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
export MAX_RESPONSE_LENGTH=$((16 * 1024))
export ROLLOUT_N=16
export FILTER_GROUPS_ENABLE=true
export NUM_WARMUP_BATCHES=2
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.9}
# Reuse the existing Qwen3.5 rollout layout to fit the 35B model across one node.
export ROLLOUT_TP=4 ROLLOUT_DP=2 ROLLOUT_EP=8

########## Training ##########
export TRAINER_MODE=separate_async
export HYBRID_ROLLOUT_ENABLE_SWITCH=false
export ACTOR_NNODES=3 ROLLOUT_NNODES=1

export ACTOR_TP=2
export ACTOR_PP=1
export ACTOR_CP=2
export ACTOR_EP=8
export ACTOR_ETP=1
export VAL_BEFORE_TRAIN=false 
export TEST_FREQ=10
export SAVE_FREQ=10
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$(((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + ACTOR_CP - 1) / ACTOR_CP))}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-9}

export PARAMETER_SYNC_STEP=4
export MAX_OFF_POLICY_THRESHOLD=12

export PARAM_OFFLOAD=False
export REF_PARAM_OFFLOAD=False
export OPTIMIZER_OFFLOAD=False
export OPTIMIZER_CPU_OFFLOAD=False

# V1 counts one global step per weight-sync cycle: 4 x 9 = 36 prompts by default.
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP))}
export TOTAL_TRAINING_STEPS=300

EXTRA=(
    # Use multi-sender broadcast with per-bucket GPU completion fences.
    "trainer.v1.sampler.max_off_policy_threshold=${MAX_OFF_POLICY_THRESHOLD}"
    '+actor_rollout_ref.actor.use_rollout_log_probs=${algorithm.rollout_correction.bypass_mode}'
    "actor_rollout_ref.rollout.max_num_seqs=384"
    # Reuse eight sampled solutions per validation problem for all five pass@k metrics.
    "actor_rollout_ref.rollout.val_kwargs.n=8"
    "trainer.validation_pass_at_ks=[1,2,3,4,8]"
    # Bound each validation transfer with the full hidden tests attached.
    "data.val_batch_size=32"
    "trainer.resume_mode=disable"
)

# Keep --check as the template's first argument when doing a config-only check.
if [[ ${1:-} == --check ]]; then
    shift
    bash "${VERL_DIR}/scripts/hope/qwen3_30a3b_template.sh" --check "${EXTRA[@]}" "$@"
else
    bash "${VERL_DIR}/scripts/hope/qwen3_30a3b_template.sh" "${EXTRA[@]}" "$@"
fi
