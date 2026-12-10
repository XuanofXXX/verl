#!/usr/bin/env bash
# run_afo scripts/hope/math/qwen35/nsys/run_vllm_ablation.sh 1
set -euo pipefail
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
cd "$VERL_DIR"
dir="$VERL_DIR/scripts/hope/math/qwen35/nsys"
model=${MODEL_PATH:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B}
samples=${MATH_SAMPLES:-}
# Expand only the default shared-disk glob.
if [[ -z ${MATH_SAMPLES:-} ]]; then
    files=("$VERL_DIR"/output/*psx2418xrw45n801/rollout_data)
    samples=${files[0]}
fi
export PATH="$VERL_DIR/.venv/bin:$PATH"
export PYTHONPATH="$dir:$VERL_DIR${PYTHONPATH:+:$PYTHONPATH}"
for lib in "$VERL_DIR"/.venv/lib/python3.12/site-packages/nvidia/*/lib; do
    export LD_LIBRARY_PATH="$lib:${LD_LIBRARY_PATH:-}"
done
export TZ=Asia/Shanghai HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_MSGPACK_ZERO_COPY_THRESHOLD=999999999
export NCCL_CUMEM_HOST_ENABLE=0
unset VLLM_TUNED_CONFIG_FOLDER
out="${VERL_OUTPUT_DIR:-$VERL_DIR/output}/$(date +%m%d_%H%M%S)_vllm_ablation_${AFO_APPID:-local}"
mkdir -p "$out"
echo "LOG_DIR: $out"
exec > >(tee -a "$out/log_rank0.log") 2>&1
if [[ "$out" != "$VERL_DIR/output/"* && ! -e "$VERL_DIR/output/${out##*/}" ]]; then
    ln -s "$out" "$VERL_DIR/output/${out##*/}"
fi
[[ -r "$samples" && -r "$model/config.json" ]] || { echo "Missing samples or model: $samples $model"; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -c 'import torch,vllm; print(vllm.__version__); assert torch.cuda.device_count()==8'
cp "$dir"/{run_vllm_ablation.sh,bench_vllm.py,q35_worker_probe.py,tune_vllm_moe.py} "$out/"
export PYTHONPATH="$out:$PYTHONPATH"
failed=0
if python -m torch.distributed.run --standalone --nproc-per-node=8 "$out/tune_vllm_moe.py" "$out" &&
    python "$out/tune_vllm_moe.py" "$out" --merge; then
    echo "MoE candidates saved under $out/tuned"
else
    echo "MoE sweep failed, continuing independent layout tests"
    failed=1
fi
run_case() {
    local name=$1 tp=$2 ar=$3 prefix=$4
    echo "$(date) start $name"
    if ! timeout -k 90s 45m python -u "$out/bench_vllm.py" "$out" "$name" --model "$model" \
        --samples "$samples" --tp "$tp" --custom "$ar" --prefix "$prefix" \
        --context "${BENCH_CONTEXT:-8192}" --decode "${BENCH_DECODE:-1024}" >"$out/$name.log" 2>&1; then
        echo "$name failed"
        tail -60 "$out/$name.log"
        failed=1
    fi
    grep '^BENCH .*"event": "measurement"' "$out/$name.log" || true
}
run_case tp4_nccl 4 0 0
run_case tp4_custom 4 1 0
run_case tp2_nccl 2 0 0
run_case tp2_custom 2 1 0
run_case tp4_prefix 4 1 1
if [[ -d "$out/tuned" ]]; then
    export VLLM_TUNED_CONFIG_FOLDER="$out/tuned"
    run_case tp4_tuned 4 1 0
fi
echo "$(date) finished, results in $out/results.jsonl"
exit "$failed"
