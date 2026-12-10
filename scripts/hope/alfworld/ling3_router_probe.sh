#!/usr/bin/env bash
# Four independent single-GPU native-routing captures of the same fixed corpus.
set -euo pipefail
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
cd "$VERL_DIR"
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
probe_libs="${VERL_DIR}/.venv/lib/python3.12/site-packages"
export LD_LIBRARY_PATH="${probe_libs}/nvidia/cublas/lib:${probe_libs}/nvidia/cudnn/lib:${probe_libs}/nvidia/nccl/lib:${probe_libs}/nvidia/nvjitlink/lib:${probe_libs}/nvidia/cufft/lib:${probe_libs}/nvidia/curand/lib:${probe_libs}/nvidia/cusolver/lib:${probe_libs}/nvidia/cusparse/lib:${probe_libs}/nvidia/cusparselt/lib:${probe_libs}/nvidia/cuda_runtime/lib:${probe_libs}/nvidia/cuda_nvrtc/lib:/usr/local/conda/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONUNBUFFERED=1
probe_root="${VERL_DIR}/output/router_analysis_20261116/probe"
probe_run="${probe_root}/runs/${AFO_APPID:?This script must run on the allocated Hope job}"
mkdir -p "$probe_run"
exec > >(tee -a "${probe_run}/launcher.log") 2>&1
printf 'Probe output: %s\n' "$probe_run"
nvidia-smi --query-gpu=name,uuid,memory.total --format=csv
IFS=',' read -r -a probe_devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
if (( ${#probe_devices[@]} < 4 )); then
    echo "Four allocated GPUs are required" >&2
    exit 1
fi
probe_variants=(B75_R75 B75_R0 B0_R0 B0_R75)
probe_pids=()
for i in 0 1 2 3; do
    probe_variant=${probe_variants[i]}
    (
        export CUDA_VISIBLE_DEVICES="${probe_devices[i]}"
        export TRITON_CACHE_DIR="/tmp/ling3_router_probe_${AFO_APPID}_${probe_variant}"
        exec python -m scripts.analysis.ling3_router_probe capture \
            --variant "$probe_variant" \
            --models "${VERL_DIR}/output/router_analysis_20261116/models" \
            --corpus "${probe_root}/corpus.jsonl" \
            --output "${probe_run}/${probe_variant}"
    ) > "${probe_run}/${probe_variant}.log" 2>&1 &
    probe_pids+=("$!")
done
probe_failed=0
for pid in "${probe_pids[@]}"; do
    if ! wait "$pid"; then probe_failed=1; fi
done
if (( probe_failed )); then
    echo "A route capture failed; inspect per-variant logs" >&2
    exit 1
fi
python -m scripts.analysis.ling3_router_probe compare \
    --corpus "${probe_root}/corpus.jsonl" \
    --results "$probe_run" \
    --output "${probe_run}/routing_comparison.json"
printf 'Probe finished: %s\n' "${probe_run}/routing_comparison.json"
