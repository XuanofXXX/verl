#!/usr/bin/env bash
set -euo pipefail

export ACTOR_NNODES=2
export ROLLOUT_NNODES=1
export RUN_PREFIX=debug_math_grpo_a2r1_R3_16k
export WANDB_EXTRA_TAGS=debug
export ROUTING_REPLAY_MODE=R3

export DEBUG=1
export VERL_R3_PROFILE=1

exec bash "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/math/qwen35/run_math_qwen35.sh" "$@"
