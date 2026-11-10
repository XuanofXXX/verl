#!/usr/bin/env bash
# CUDA_VISIBLE_DEVICES=4 bash benchmark/harbor_me2b/serve_ling3.sh
# Harbor: api_base=http://127.0.0.1:18080/v1, model_name=openai/ling3-tiny
set -euo pipefail

repo_root=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl
: "${CUDA_VISIBLE_DEVICES:?Select idle GPUs explicitly, e.g. CUDA_VISIBLE_DEVICES=4}"
model_path=${MODEL_PATH:-$repo_root/models/inclusionAI/Ling-3.0-tiny}
served_model_name=${SERVED_MODEL_NAME:-ling3-tiny}

# 日志目录；每次启动生成独立日志文件。
log_dir="${LOG_DIR:-$repo_root/logs/vllm}"
mkdir -p "$log_dir"
timestamp=$(date +"%Y%m%d_%H%M%S")
log_file="$log_dir/ling3_${timestamp}.log"

# 将 stdout 和 stderr 同时写入日志文件和终端。
exec > >(tee -a "$log_file") 2>&1
echo "Model: $model_path"
echo "Served model: $served_model_name"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "Log file: $log_file"
echo "API base: http://127.0.0.1:${PORT:-18080}/v1"
echo "===== vLLM started at $(date) ====="

# Ling 的混合 KDA/MLA 架构使用 align 模式缓存；解析器使用 ling3。
exec "${VLLM_PYTHON:-$repo_root/.venv/bin/python}" \
  -m vllm.entrypoints.openai.api_server \
  --model "$model_path" \
  --served-model-name "$served_model_name" \
  --trust-remote-code \
  --host 127.0.0.1 \
  --port "${PORT:-18080}" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-1}" \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --dtype bfloat16 \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}" \
  --max-model-len "${MAX_MODEL_LEN:-131072}" \
  --max-num-seqs "${MAX_NUM_SEQS:-64}" \
  --enable-auto-tool-choice \
  --data-parallel-backend mp \
  --tool-call-parser ling3 \
  --reasoning-parser ling3 \
  "$@"

  # --data-parallel-size 4 \