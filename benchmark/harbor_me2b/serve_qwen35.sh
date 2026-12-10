#!/usr/bin/env bash
set -euo pipefail

repo_root="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl"
export CUDA_VISIBLE_DEVICES=4,5
export TENSOR_PARALLEL_SIZE=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
: "${CUDA_VISIBLE_DEVICES:?Select idle GPUs explicitly, e.g. CUDA_VISIBLE_DEVICES=4,5,6,7}"
model_path=${MODEL_PATH:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B}


# 日志目录
log_dir="${LOG_DIR:-$repo_root/logs/vllm}"
mkdir -p "$log_dir"

# 每次启动生成独立日志文件
timestamp=$(date +"%Y%m%d_%H%M%S")
log_file="$log_dir/qwen35_${timestamp}.log"

echo "Model: $model_path"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Log file: $log_file"

# 将 stdout 和 stderr 同时写入日志文件和终端
exec > >(tee -a "$log_file") 2>&1

echo "===== vLLM started at $(date) ====="

exec "${VLLM_PYTHON:-$repo_root/.venv/bin/python}" \
  -m vllm.entrypoints.openai.api_server \
  --model "$model_path" \
  --served-model-name qwen35-35b-a3b \
  --host 127.0.0.1 \
  --port "${PORT:-18080}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-2}" \
  --enable-expert-parallel \
  --enable-prefix-caching \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.85 \
  --max-num-seqs "${MAX_NUM_SEQS:-512}" \
  --language-model-only \
  --reasoning-parser qwen3 \
  "$@"
  

  # --max-model-len "${MAX_MODEL_LEN:-32768}" \