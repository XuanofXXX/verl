#!/usr/bin/env bash
set -euo pipefail

export ACTOR_NNODES=3
export ROLLOUT_NNODES=1
export DEBUG=1
export VERL_GRAD_TRACE=1
export SAVE_FREQ=10
export PPO_MINI_BATCH_SIZE=9
export PPO_MAX_TOKEN_LEN_PER_GPU=auto

exec bash "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/math/qwen35/run_math_qwen35.sh" "$@"
