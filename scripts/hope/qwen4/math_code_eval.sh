#!/usr/bin/env bash
# Single AFO node, two independent TP4 replicas.
set -euo pipefail
repo=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
cd "$repo"
export MODEL_PATH=${MODEL_PATH:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen4-35B-A3B}
export PATH="$repo/.venv/bin:$PATH" PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VLLM_USE_V2_MODEL_RUNNER=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export CODECONTESTS_TESTLIB="$repo/data/codecontestsplus_runtime/testlib.h"
export CODECONTESTS_PYTHON=/usr/local/conda/envs/py312/bin/python CODECONTESTS_FAST_START=1
out="${VERL_OUTPUT_DIR:-$repo/output}/qwen4_math_code_${AFO_APPID:?}"
mkdir -p "$out"
exec >"$out/log_rank0.log" 2>&1
echo "Running $MODEL_PATH in $out"
nvidia-smi
for rank in 0 1; do
    devices=$((rank*4))
    CUDA_VISIBLE_DEVICES="$devices,$((devices+1)),$((devices+2)),$((devices+3))" \
        .venv/bin/python -u scripts/analysis/qwen4_eval.py "$out" "$rank" >"$out/replica_$rank.log" 2>&1 &
    pids[rank]=$!
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
.venv/bin/python scripts/analysis/qwen4_eval.py "$out" summary
exit "$status"
