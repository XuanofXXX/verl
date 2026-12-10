#!/usr/bin/env bash
# Run with two Actor nodes. Both layouts use DP4 and the same packed-token budget.
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export BENCH_EXPERIMENT=math_grpo_a2r1_tp2ep8cp4_no_offload.sh
export ACTOR_LAYOUTS="1:8:4 2:8:2"
export ACTOR_OFFLOAD_MODES=script ACTOR_RECOMPUTE_MODES=script
exec bash "${VERL_DIR}/scripts/hope/math/qwen35/parallel_test/actor_bench.sh" "$@"
