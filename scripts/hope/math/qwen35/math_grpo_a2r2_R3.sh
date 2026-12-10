#!/usr/bin/env bash
set -euo pipefail

export RUN_PREFIX=math_grpo_r3_a2r2
export ACTOR_NNODES=2
export ROLLOUT_NNODES=2
export NUM_WARMUP_BATCHES=10
export VERL_R3_PROFILE=0

exec bash "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/math/qwen35/run_math_qwen35.sh" "$@"
