#!/usr/bin/env bash
# Qwen3.5 CodeContests GRPO with Muon and token TIS. Submit with 4 workers (2 actor + 2 rollout).
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export DATA=code
export RUN_PREFIX=code_grpo_muon_tis WANDB_EXTRA_TAGS=tis
export ACTOR_NNODES=2 ROLLOUT_NNODES=2

export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true

# Cap the old-native / rollout token weight before weighting the PPO loss.
export BYPASS_MODE=false ROLLOUT_RS=null
export POLICY_LOSS_MODE=vanilla ROLLOUT_IS=token
export ROLLOUT_IS_THRESHOLD=${ROLLOUT_IS_THRESHOLD:-2.0} ROLLOUT_IS_BATCH_NORMALIZE=false

# Each 100-vCPU node also runs training or rollout. Leave headroom for those workers.
export CODECONTESTS_LOCAL_CONCURRENCY=${CODECONTESTS_LOCAL_CONCURRENCY:-96}

# 8 prompts per mini-batch, two updates per weight sync.
export PPO_MINI_BATCH_SIZE=8
export PARAMETER_SYNC_STEP=2
export NUM_WARMUP_BATCHES=${NUM_WARMUP_BATCHES:-10}
export ROLLOUT_MAX_NUM_SEQS=256
export FILTER_GROUPS_ENABLE=true
export LOGPROB_DECOMPOSITION_INTERVAL=1
export PRECOMPUTE_OLD_LOG_PROBS=false
# Apply the reference run's soft overlength penalty on top of the code judge.
# export SOFT_OVERLONG_PUNISHMENT=true
export MAX_RESPONSE_LENGTH=$((40 * 1024))

export ACTOR_CP=4

export ACTOR_OPTIMIZER=muon USE_LAYER_WISE_DISTRIBUTED_OPTIMIZER=true
export ACTOR_LR=${ACTOR_LR:-1e-6}
export MUON_MATCH_ADAMW_UPDATE_RMS=false MUON_SCALE_MODE=spectral
export MUON_MOMENTUM=0.80 MUON_NESTEROV=true
export MUON_NUM_NS_STEPS=5 MUON_COEFFICIENT_TYPE=quintic
export MUON_SCALAR_OPTIMIZER=adam MUON_SPLIT_QKV=false
export MUON_TP_MODE=${MUON_TP_MODE:-duplicated}

args=()
if [[ ${1:-} == --check ]]; then
    args+=(--check)
    shift
fi
exec bash "$VERL_DIR/scripts/hope/qwen35/run_qwen35.sh" "${args[@]}" \
    "++reward.worker_env_vars.CODECONTESTS_FAST_START='${CODECONTESTS_FAST_START:-1}'" \
    actor_rollout_ref.actor.optim.muon_extra_scale_factor=0.2  "$@"
