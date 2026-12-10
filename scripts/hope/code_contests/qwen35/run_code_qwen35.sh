#!/usr/bin/env bash
# Qwen3.5-35B-A3B single-turn CodeContests GRPO. Defaults to V1 separate_async, R3, A3R1, 16k.
# Copy a short experiment script next to this file and export only its differences.
# Local example: PPO_MINI_BATCH_SIZE=4 bash run_code_qwen35.sh --check trainer.test_freq=5
set -euo pipefail

########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export MODEL_PATH=${MODEL_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"}
export MODEL_NAME=qwen35_35b_a3b
export DIST_CKPT_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/models/Qwen3.5-35B-A3B-mcore"
export TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-true}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}

export FLA_CACHE_MODE=full
export FLA_CONFIG_DIR="${VERL_DIR}/scripts/hope/runtime_cache/fla_configs/a100"

########## Data ##########
code_dir=${CODECONTESTS_DATA_DIR:-"${VERL_DIR}/data/codecontests_checkers_filtered_quarantine_20261022"}
eval_dir=${CODE_EVAL_DIR:-"${VERL_DIR}/data/codecontests_livecodebench_v6"}
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${code_dir}/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH-"${eval_dir}/codecontests_valid.parquet,${eval_dir}/codecontests_test.parquet,${eval_dir}/livecodebench_v6.parquet"}
export CUSTOM_REWARD_FUNCTION_PATH=${CUSTOM_REWARD_FUNCTION_PATH:-"${VERL_DIR}/examples/codecontests/livecodebench_reward.py"}
export CODECONTESTS_TESTLIB=${CODECONTESTS_TESTLIB:-"${VERL_DIR}/data/codecontestsplus_runtime/testlib.h"}

########## Algorithm ##########
export ADV_ESTIMATOR=${ADV_ESTIMATOR:-grpo}
export POLICY_LOSS_MODE=${POLICY_LOSS_MODE:-vanilla}
export BYPASS_MODE=${BYPASS_MODE:-false}
export USE_KL_IN_REWARD=${USE_KL_IN_REWARD:-false}
export USE_KL_LOSS=${USE_KL_LOSS:-false}
export ROUTING_REPLAY_MODE=${ROUTING_REPLAY_MODE:-R3}
export ENABLE_ROLLOUT_ROUTING_REPLAY=${ENABLE_ROLLOUT_ROUTING_REPLAY:-true}


export ENABLE_ROUTING_DRIFT_METRIC=${ENABLE_ROUTING_DRIFT_METRIC:-true}
export ENABLE_POLICY_ROUTER_DRIFT=${ENABLE_POLICY_ROUTER_DRIFT:-false}
export PARAMETER_METRICS_INTERVAL=${PARAMETER_METRICS_INTERVAL:-0}
export HIDDEN_STATE_METRICS_INTERVAL=${HIDDEN_STATE_METRICS_INTERVAL:-1}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}


if [[ $ROUTING_REPLAY_MODE == R3 ]]; then
    export LOGPROB_DECOMPOSITION_INTERVAL=${LOGPROB_DECOMPOSITION_INTERVAL-1}
    export VERL_R3_PROFILE=${VERL_R3_PROFILE:-0}
    export PRECOMPUTE_OLD_LOG_PROBS=${PRECOMPUTE_OLD_LOG_PROBS:-true}
fi

########## Rollout ##########
export ENABLE_THINKING=${ENABLE_THINKING:-true}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export ROLLOUT_N=${ROLLOUT_N:-16}
export FILTER_GROUPS_ENABLE=${FILTER_GROUPS_ENABLE:-true}
export NUM_WARMUP_BATCHES=${NUM_WARMUP_BATCHES:-3}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.9}
export ROLLOUT_TP=${ROLLOUT_TP:-4}
export ROLLOUT_DP=${ROLLOUT_DP:-2}
export ROLLOUT_EP=${ROLLOUT_EP:-8}
export ROLLOUT_SCHEDULING_POLICY=priority


########## Training ##########
export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export HYBRID_ROLLOUT_ENABLE_SWITCH=${HYBRID_ROLLOUT_ENABLE_SWITCH:-false}
export ACTOR_NNODES=${ACTOR_NNODES:-3}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-1}
export ACTOR_TP=${ACTOR_TP:-2}
export ACTOR_PP=${ACTOR_PP:-1}
export ACTOR_CP=${ACTOR_CP:-2}
export ACTOR_EP=${ACTOR_EP:-8}
export ACTOR_ETP=${ACTOR_ETP:-1}

# "auto" divides the full sequence across context-parallel ranks, rounding up.
if [[ ${PPO_MAX_TOKEN_LEN_PER_GPU:-} == auto ]]; then
    PPO_MAX_TOKEN_LEN_PER_GPU=$(((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + ACTOR_CP - 1) / ACTOR_CP))
fi
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
export PARAMETER_SYNC_STEP=${PARAMETER_SYNC_STEP:-4}
# V1 counts one global step per weight sync (8 x 4 = 32 prompts by default).
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP))}
export MAX_OFF_POLICY_THRESHOLD=${MAX_OFF_POLICY_THRESHOLD:-12}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-300}

export PARAM_OFFLOAD=${PARAM_OFFLOAD:-False}
export REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-False}
export OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-False}
export OPTIMIZER_CPU_OFFLOAD=${OPTIMIZER_CPU_OFFLOAD:-False}
export VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}

export TEST_FREQ=${TEST_FREQ:-10}
export SAVE_FREQ=${SAVE_FREQ:-20}

########## Experiment ##########
export RUN_PREFIX=${RUN_PREFIX:-code_grpo_a${ACTOR_NNODES}r${ROLLOUT_NNODES}_${ROUTING_REPLAY_MODE}}
export WANDB_PREFLIGHT=${WANDB_PREFLIGHT:-0}
export WANDB_TAGS=${WANDB_TAGS-"${MODEL_NAME},code_contests,grpo_no_kl,${TRAINER_MODE},${ROUTING_REPLAY_MODE}${WANDB_EXTRA_TAGS:+,${WANDB_EXTRA_TAGS}}"}

# Keep --check first and caller overrides last.
args=()
if [[ ${1:-} == --check ]]; then
    args+=(--check)
    shift
fi
args+=(
    "trainer.v1.sampler.max_off_policy_threshold=${MAX_OFF_POLICY_THRESHOLD}"
    '+actor_rollout_ref.actor.use_rollout_log_probs=${algorithm.rollout_correction.bypass_mode}'
    "actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-384}"
    "actor_rollout_ref.rollout.val_kwargs.n=${VAL_ROLLOUT_N:-8}"
    "trainer.validation_pass_at_ks=${VALIDATION_PASS_AT_KS:-[1,2,3,4,8]}"
    "data.val_batch_size=${VAL_BATCH_SIZE:-32}"
    "++reward.custom_reward_function.reward_kwargs.livecodebench_judge='${eval_dir}/testing_util.py'"
    "++reward.worker_env_vars.CODECONTESTS_TESTLIB='${CODECONTESTS_TESTLIB}'"
    "trainer.resume_mode=${RESUME_MODE:-disable}"
)
exec bash "$VERL_DIR/scripts/hope/qwen3_30a3b_template.sh" "${args[@]}" "$@"
