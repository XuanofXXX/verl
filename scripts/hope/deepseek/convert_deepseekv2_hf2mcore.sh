#!/usr/bin/env bash
# Convert the legacy DeepSeek MoE 16B HF checkpoint to an EP=8 MCore
# distributed checkpoint. Submit this script with one 8-GPU worker.
set -euo pipefail

cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl
source .venv/bin/activate

HF_MODEL=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat
MCORE_MODEL=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/models/deepseek-V2-Lite-chat-mcore-ep8

# 64 routed experts / 8 ranks = 8 local experts per rank.
# Megatron-Core JIT-compiles a small CUDA extension while importing.  Its default
# cache is shared by jobs and can retain a stale `lock` file after interruption,
# causing every later run to wait forever in torch.utils.file_baton.  Use a fresh
# node-local cache for this launch; torchrun children inherit the same directory.
RUN_ID="${AFO_APPID:-$(date +%Y%m%d-%H%M%S)-$$}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${TMPDIR:-/tmp}/verl_torch_extensions/deepseek-moe16b-${RUN_ID}}"
mkdir -p "${TORCH_EXTENSIONS_DIR}"
echo "TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR}"

torchrun --standalone --nproc_per_node=8 -m scripts.converter_hf_to_mcore \
    --hf_model_path "${HF_MODEL}" \
    --output_path "${MCORE_MODEL}" \
    --ep_size 8 \
    --trust_remote_code
