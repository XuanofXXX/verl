#!/usr/bin/env bash
# Use TP1 × CP4 × DP2 for the actor while holding rollout concurrency fixed.
set -euo pipefail

export RUN_PREFIX=ling3_alfworld_grpo_fully_async_util_actor_dp2
export ACTOR_TP=1 ACTOR_CP=4
export CONCURRENT_SAMPLES_PER_REPLICA=2
export TOTAL_SYNC_CYCLES=3 GPU_UTIL_INTERVAL_SECONDS=2
export VAL_BEFORE_TRAIN=false TEST_FREQ=-1

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
exec bash "${VERL_DIR}/scripts/hope/alfworld/ling3_grpo_alfworld_fully_async.sh" "$@"
