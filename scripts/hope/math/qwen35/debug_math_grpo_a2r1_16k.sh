#!/usr/bin/env bash
set -euo pipefail

export ACTOR_NNODES=2
export ROLLOUT_NNODES=1
export RUN_PREFIX=debug_math_grpo_a2r1_16k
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
export ACTOR_LR=${ACTOR_LR:-1e-6}
export MUON_TP_MODE=${MUON_TP_MODE:-duplicated}

exec bash "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/math/qwen35/run_math_qwen35.sh" "$@"
