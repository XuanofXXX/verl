#!/usr/bin/env bash
# Qwen3.5 math GRPO with R2.5 and token TIS, 2 Actor nodes and 2 rollout nodes.
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export ACTOR_NNODES=2 ROLLOUT_NNODES=2
export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export ROUTING_REPLAY_MODE=R2.5
export RUN_PREFIX=math_grpo_muon_64bs_r2.5 
export WANDB_EXTRA_TAGS=r25
export ROUTING_REPLAY_MARGIN=${ROUTING_REPLAY_MARGIN:-0.01}
export ROUTING_REPLAY_LOCK_OLD=${ROUTING_REPLAY_LOCK_OLD:-false}

export DATA=math
export NUM_WARMUP_BATCHES=10
export ROLLOUT_MAX_NUM_SEQS=256

export FILTER_GROUPS_ENABLE=true
export MAX_RESPONSE_LENGTH=$((32 * 1024))
export PPO_MINI_BATCH_SIZE=8
export PARAMETER_SYNC_STEP=2
# export ACTOR_UPDATE_MAX_TOKEN_LEN_PER_GPU=14336

export LOGPROB_DECOMPOSITION_INTERVAL=1
export ACTOR_CP=4

########## Optimizer ##########
export ACTOR_OPTIMIZER=muon
export USE_LAYER_WISE_DISTRIBUTED_OPTIMIZER=true
# MiniMax M4 §2.3 scales each matrix by 0.2 * sqrt(max(rows, cols)).
export MUON_MATCH_ADAMW_UPDATE_RMS=false
export MUON_SCALE_MODE=spectral
MUON_EXTRA_SCALE_FACTOR=0.2
# Try the M4 online distillation momentum settings (§6.3.3) in async GRPO.
export MUON_MOMENTUM=0.80
export MUON_NESTEROV=true
# Keep the existing kernel and matrix layout. M4 uses custom coefficients and per-head splits.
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
else
    nsys --version
fi
args+=("actor_rollout_ref.actor.optim.muon_extra_scale_factor=${MUON_EXTRA_SCALE_FACTOR}")
exec bash "$VERL_DIR/scripts/hope/qwen35/run_qwen35.sh" "${args[@]}" "$@"
