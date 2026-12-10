#!/usr/bin/env bash
set -euo pipefail

export ACTOR_NNODES=2
export ROLLOUT_NNODES=1
export RUN_PREFIX=debug_math_grpo_a2r1_muon
export WANDB_EXTRA_TAGS=debug
export ROUTING_REPLAY_MODE=disabled

export DEBUG=1
# export VERL_R3_PROFILE=1


########## Optimizer ##########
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
# Keep the Adam baseline LR; derive the Muon extra scale from Adam beta1
# (sqrt((1-beta1)/(1+beta1)), about 0.2294 at beta1=0.9).
# This is an analytic scale match, not a guarantee of identical update norms.
export ACTOR_LR=2e-6
# Disable standard fused-QKV splitting below: Ling has hybrid KDA/MLA projections.
# Full-matrix Newton-Schulz across TP shards; EP/PP ownership is unchanged.
export MUON_TP_MODE=${MUON_TP_MODE:-duplicated}

exec bash "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/math/qwen35/run_math_qwen35.sh" "$@"
