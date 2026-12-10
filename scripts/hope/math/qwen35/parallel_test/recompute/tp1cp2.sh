#!/usr/bin/env bash
# Two Actor nodes. Keep the same batch and layout, reducing recomputation as memory permits.
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export BENCH_EXPERIMENT=math_grpo_a2r1_tp2ep8cp4_no_offload.sh
export BENCH_BASE_CONFIG="${VERL_DIR}/output/benchmarks/actor/qwen35_actor_bench_psx1mpc7xru4vuomj/base_rank0.yaml"
export ACTOR_LAYOUTS="1:8:2"
export ACTOR_OFFLOAD_MODES=script ACTOR_RECOMPUTE_MODES="script block38 block36 block32"
if [[ ${1:-} != --check ]]; then
    out="${VERL_OUTPUT_DIR:-${VERL_DIR}/output}/benchmarks/actor/qwen35_actor_bench_${AFO_APPID:?}"
    mkdir -p "$out"
    nvidia-smi --query-gpu=name,memory.total --format=csv > "$out/gpus-$(hostname).csv" || true
fi
exec bash "${VERL_DIR}/scripts/hope/math/qwen35/parallel_test/actor_bench.sh" "$@"
