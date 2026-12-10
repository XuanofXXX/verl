#!/usr/bin/env bash
# From scripts/hope: ./run_afo math/qwen35/parallel_test/actor_bench_tp2ep8cp4_no_offload.sh 2
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export BENCH_EXPERIMENT=math_grpo_a2r1_tp2ep8cp4_no_offload.sh
export ACTOR_LAYOUTS=script ACTOR_OFFLOAD_MODES=script
exec bash "${VERL_DIR}/scripts/hope/math/qwen35/parallel_test/actor_bench.sh" "$@"
