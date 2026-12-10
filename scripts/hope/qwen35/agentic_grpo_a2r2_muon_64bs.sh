#!/usr/bin/env bash
# Qwen3.5 TMax/ME2B GRPO with Muon. Submit with 4 workers (2 actor + 2 rollout).
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export DATA=agentic RUN_PREFIX=agentic_grpo_muon_64bs
export ACTOR_NNODES=2 ROLLOUT_NNODES=2
export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export ROUTING_REPLAY_MODE=disabled

# Four prompts per mini-batch, four updates (16 prompts) per weight sync.
export PPO_MINI_BATCH_SIZE=4 PARAMETER_SYNC_STEP=4
export NUM_WARMUP_BATCHES=1 
export ROLLOUT_MAX_NUM_SEQS=256
export FILTER_GROUPS_ENABLE=true FILTER_GROUPS_METRIC=reward

# Keep the TMax verifier reward and the common launcher's 8k + 40k episode budget.
export SOFT_OVERLONG_PUNISHMENT=false
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-auto}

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
    actor_rollout_ref.actor.optim.muon_extra_scale_factor=0.2 "$@"
