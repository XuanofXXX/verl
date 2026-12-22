#!/usr/bin/env bash
# Qwen3.5 Math Muon GRPO, R2 routing with V1 strict-rollout logprob diagnostics.
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export DATA=math
export RUN_PREFIX=math_grpo_muon_64bs_r2
export WANDB_EXTRA_TAGS=r2
export ACTOR_NNODES=2 ROLLOUT_NNODES=2
export TRAINER_MODE=separate_async

# Zero margin lets old choose native experts. New reuses their IDs and recomputes
# gate weights. The R2.5 path keeps rollout routes available for the R3 probes.
export ROUTING_REPLAY_MODE=R2.5
export ROUTING_REPLAY_MARGIN=0.0
export ROUTING_REPLAY_LOCK_OLD=true
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export BYPASS_MODE=false
export PRECOMPUTE_OLD_LOG_PROBS=true
export LOGPROB_DECOMPOSITION_INTERVAL=1

# Match the Math R3 run. Each sync covers 2 updates of 8 prompts each.
export NUM_WARMUP_BATCHES=10
export ROLLOUT_MAX_NUM_SEQS=256
export FILTER_GROUPS_ENABLE=true
export PPO_MINI_BATCH_SIZE=8
export PARAMETER_SYNC_STEP=2
export ACTOR_CP=4

export ACTOR_OPTIMIZER=muon
export USE_LAYER_WISE_DISTRIBUTED_OPTIMIZER=true
export MUON_MATCH_ADAMW_UPDATE_RMS=false
export MUON_SCALE_MODE=spectral
export MUON_MOMENTUM=0.80
export MUON_NESTEROV=true
export MUON_NUM_NS_STEPS=5
export MUON_COEFFICIENT_TYPE=quintic
export MUON_SCALAR_OPTIMIZER=adam
export MUON_SPLIT_QKV=false
export ACTOR_LR=${ACTOR_LR:-1e-6}
export MUON_TP_MODE=${MUON_TP_MODE:-duplicated}

args=()
if [[ ${1:-} == --check ]]; then
    args+=(--check)
    shift
fi
args+=("actor_rollout_ref.actor.optim.muon_extra_scale_factor=0.2")
exec bash "$VERL_DIR/scripts/hope/qwen35/run_qwen35.sh" "${args[@]}" "$@"
