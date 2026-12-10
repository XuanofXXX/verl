#!/usr/bin/env bash
# Qwen3.5-35B-A3B: V1 separate async GRPO, one actor node and one rollout node.
set -euo pipefail

########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export MODEL_PATH=${MODEL_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"}
export MODEL_NAME=qwen35_35b_a3b
export DIST_CKPT_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/models/Qwen3.5-35B-A3B-mcore"
export TMAX_DATA_DIR=${TMAX_DATA_DIR:-${VERL_DIR}/data/tmax_me2b/subset100}
export TMAX_AGENT_CONFIG=${TMAX_DATA_DIR}/agent_loop.yaml
export PYTHONPATH="${VERL_DIR}:${VERL_DIR}/benchmark${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_CONFIG_PATH="${TMAX_DATA_DIR}"
export VERL_CONFIG_NAME=trainer.yaml
export RUNTIME_ENV="${TMAX_DATA_DIR}/runtime_env.yaml"

export TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-true}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}

export FLA_CACHE_MODE=full
export FLA_CONFIG_DIR="${VERL_DIR}/scripts/hope/runtime_cache/fla_configs/a100"

########## Data ##########

export TRAIN_DATA_PATH="${TMAX_DATA_DIR}/train.parquet"
export TEST_DATA_PATH="${TMAX_DATA_DIR}/valid.parquet"
export CUSTOM_REWARD_FUNCTION_PATH=""

# DAPO math, single-turn CodeContests, ALFWorld and TMax/ME2B.
export TMAX_TRAIN_REPEAT=${TMAX_TRAIN_REPEAT:-1}
# Qwen3.5 uses <function=...>/<parameter=...> for bash calls.
export ROLLOUT_TOOL_FORMAT=qwen3_coder

########## Experiment ##########
export RUN_PREFIX="tmax_a2r2"
export WANDB_TAGS="${MODEL_NAME},mixed,math,codecontests,alfworld,tmax,grpo_no_kl,separate_async"

########## Algorithm ##########
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=vanilla
export BYPASS_MODE=false
export USE_KL_IN_REWARD=false
export USE_KL_LOSS=false
# export ENABLE_REGRET_IS=false ENABLE_RSPO=false
export ROUTING_REPLAY_MODE=R3
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true
export PARAMETER_METRICS_INTERVAL=0
export HIDDEN_STATE_METRICS_INTERVAL=1
# export PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
# export GRADIENT_METRICS_INCLUDE=${GRADIENT_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
# export UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}

########## Rollout ##########
export ENABLE_THINKING=false
export MAX_PROMPT_LENGTH=8192
export MAX_RESPONSE_LENGTH=$((40 * 1024))
export ROLLOUT_N=32
export FILTER_GROUPS_ENABLE=true
export NUM_WARMUP_BATCHES=${NUM_WARMUP_BATCHES:-3}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.9}

export ROLLOUT_TP=2 ROLLOUT_DP=4 ROLLOUT_EP=8
export ROLLOUT_SCHEDULING_POLICY=priority


########## Training ##########
export TRAINER_MODE=separate_async
export HYBRID_ROLLOUT_ENABLE_SWITCH=false
export ACTOR_NNODES=2 
export ROLLOUT_NNODES=2
export ACTOR_TP=2
export ACTOR_PP=1
export ACTOR_CP=2
export ACTOR_EP=8
export ACTOR_ETP=1

if [[ ${PPO_MAX_TOKEN_LEN_PER_GPU:-} == auto ]]; then
    PPO_MAX_TOKEN_LEN_PER_GPU=$(((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + ACTOR_CP - 1) / ACTOR_CP))
fi
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((24 * 1024))}

export PPO_MINI_BATCH_SIZE=2
export PARAMETER_SYNC_STEP=4
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP))}

export MAX_OFF_POLICY_THRESHOLD=10
export TOTAL_TRAINING_STEPS=100

export PARAM_OFFLOAD=False
export REF_PARAM_OFFLOAD=False
export OPTIMIZER_OFFLOAD=False
export OPTIMIZER_CPU_OFFLOAD=False

export LOGPROB_DECOMPOSITION_INTERVAL=1

export VAL_BEFORE_TRAIN=false 
export TEST_FREQ=10
export SAVE_FREQ=20

export TMAX_COMMAND_TIMEOUT=${TMAX_COMMAND_TIMEOUT:-60}
export TMAX_EPISODE_TIMEOUT=${TMAX_EPISODE_TIMEOUT:-600}
export TMAX_VERIFIER_TIMEOUT=${TMAX_VERIFIER_TIMEOUT:-120}
# Optional override; the template defaults trial logs to LOG_DIR.
TMAX_LOG_DIR=${TMAX_LOG_DIR:-}

cd "${VERL_DIR}"
"${VERL_DIR}/.venv/bin/python" -m examples.tmax.configure_me2b \
    --preflight "${TMAX_AGENT_CONFIG}" --train-batch-size "${TRAIN_BATCH_SIZE}"
if [[ ${PREFLIGHT_ONLY:-0} == 1 ]]; then
    exit 0
fi

export EXTRA=(
    "actor_rollout_ref.rollout.agent.agent_loop_config_path='${TMAX_AGENT_CONFIG}'"
    "tmax.sandbox.command_timeout=${TMAX_COMMAND_TIMEOUT}"
    "tmax.sandbox.episode_timeout=${TMAX_EPISODE_TIMEOUT}"
    "tmax.sandbox.verifier_timeout_override=${TMAX_VERIFIER_TIMEOUT}"
    # "actor_rollout_ref.rollout.val_kwargs.n=8"
    "trainer.validation_pass_at_ks=[1,2]"
    "trainer.v1.sampler.max_off_policy_threshold=${MAX_OFF_POLICY_THRESHOLD}"
    '+actor_rollout_ref.actor.use_rollout_log_probs=${algorithm.rollout_correction.bypass_mode}'
    "actor_rollout_ref.rollout.max_num_seqs=384"
    # Reuse eight sampled solutions per validation problem for all five pass@k metrics.
    "data.val_batch_size=8"
    "trainer.resume_mode=disable"
)

if [[ -n "${TMAX_LOG_DIR}" ]]; then
    EXTRA+=("tmax.sandbox.log_dir='${TMAX_LOG_DIR}'")
fi
cd "${VERL_DIR}/scripts/hope"

if [[ ${1:-} == --check ]]; then
    shift
    bash "${VERL_DIR}/scripts/hope/qwen3_30a3b_template.sh" --check "${EXTRA[@]}" "$@"
else
    bash "${VERL_DIR}/scripts/hope/qwen3_30a3b_template.sh" "${EXTRA[@]}" "$@"
fi