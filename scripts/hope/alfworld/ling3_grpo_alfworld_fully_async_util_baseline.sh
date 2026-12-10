#!/usr/bin/env bash
# Control: TP2 × CP4 actor, eight TP1 rollout replicas, two prompt groups per replica.
set -euo pipefail

export RUN_PREFIX=ling3_alfworld_grpo_fully_async_util_baseline
export ACTOR_TP=2 ACTOR_CP=4
export CONCURRENT_SAMPLES_PER_REPLICA=2
export TOTAL_SYNC_CYCLES=3 GPU_UTIL_INTERVAL_SECONDS=2
export VAL_BEFORE_TRAIN=false TEST_FREQ=-1

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
exec bash "${VERL_DIR}/scripts/hope/alfworld/ling3_grpo_alfworld_fully_async.sh" "$@"
