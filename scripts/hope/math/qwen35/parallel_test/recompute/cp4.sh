#!/usr/bin/env bash
set -euo pipefail

export BENCH_EXPERIMENT=math_grpo_a2r1_tp2ep8cp4_no_offload.sh
export BENCH_BASE_CONFIG=output/benchmarks/actor/qwen35_actor_bench_psx1fzfyxru4vuomj/base_rank0.yaml
export ACTOR_LAYOUTS=2:8:4 ACTOR_OFFLOAD_MODES=script
export ACTOR_RECOMPUTE_MODES="script block20 none"
exec bash "${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}/scripts/hope/math/qwen35/parallel_test/actor_bench.sh" "$@"
