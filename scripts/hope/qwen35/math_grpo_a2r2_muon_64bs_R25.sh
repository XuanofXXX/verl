#!/usr/bin/env bash
# Qwen3.5 math GRPO with R2.5 and token TIS, 2 Actor nodes and 2 rollout nodes.
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export ACTOR_NNODES=2 ROLLOUT_NNODES=2
export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export RUN_PREFIX=math_grpo_muon_64bs_r2.5 
export WANDB_EXTRA_TAGS=r25

export ROUTING_REPLAY_MODE=R2.5 ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ROUTING_REPLAY_MARGIN=${ROUTING_REPLAY_MARGIN:-0.01}
export ROUTING_REPLAY_LOCK_OLD=${ROUTING_REPLAY_LOCK_OLD:-false}
export LOGPROB_DECOMPOSITION_INTERVAL=${LOGPROB_DECOMPOSITION_INTERVAL:-1}

export BYPASS_MODE=false 
export ROLLOUT_RS=null
# Cap the old / rollout token weight before weighting the PPO loss.
export POLICY_LOSS_MODE=vanilla
# export ROLLOUT_IS=token
# export ROLLOUT_IS_THRESHOLD=${ROLLOUT_IS_THRESHOLD:-2.0} 
# export ROLLOUT_IS_BATCH_NORMALIZE=false

# Same data, rollout schedule and optimizer as math_grpo_a2r2_muon_64bs.sh.
export DATA=math
export NUM_WARMUP_BATCHES=1 ROLLOUT_MAX_NUM_SEQS=256
# export SOFT_OVERLONG_PUNISHMENT=true 
export FILTER_GROUPS_METRIC=reward 
export FILTER_GROUPS_ENABLE=true
export MAX_RESPONSE_LENGTH=$((20 * 1024))
export PPO_MINI_BATCH_SIZE=16 
export PARAMETER_SYNC_STEP=4
export ACTOR_UPDATE_MAX_TOKEN_LEN_PER_GPU=14336

export ACTOR_OPTIMIZER=muon USE_LAYER_WISE_DISTRIBUTED_OPTIMIZER=true
export MUON_MATCH_ADAMW_UPDATE_RMS=false MUON_SCALE_MODE=spectral
export MUON_MOMENTUM=0.80 MUON_NESTEROV=true
export MUON_NUM_NS_STEPS=5 MUON_COEFFICIENT_TYPE=quintic
export MUON_SCALAR_OPTIMIZER=adam MUON_SPLIT_QKV=false
export ACTOR_LR=${ACTOR_LR:-1e-6} MUON_TP_MODE=${MUON_TP_MODE:-duplicated}

args=()
if [[ ${1:-} == --check ]]; then
    args+=(--check)
    shift
fi
args+=(
    "actor_rollout_ref.actor.optim.muon_extra_scale_factor=0.2"
    "++trainer.v1.sampler.sampler_kwargs.math_curriculum.penalized_keep=${PENALIZED_KEEP:-0.5}"
    "++trainer.v1.sampler.sampler_kwargs.math_curriculum.wrong_keep=${WRONG_KEEP:-0.25}"
)
exec bash "$VERL_DIR/scripts/hope/qwen35/run_qwen35.sh" "${args[@]}" "$@"
