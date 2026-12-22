#!/usr/bin/env bash
set -euo pipefail
repo=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export MODEL_PATH=${MODEL_PATH:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B}
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}" PATH="$repo/.venv/bin:$PATH"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export ROLLOUT_MAX_NUM_SEQS=96
cd "$repo"
rank=$(.venv/bin/python -c 'import json,os; print(json.loads(os.environ["AFO_ENV_CLUSTER_SPEC"])["index"])')
out="${VERL_OUTPUT_DIR:-$repo/output}/aime_thinking_${AFO_APPID:?}/rank_$rank"
mkdir -p "$out"
exec .venv/bin/python -u scripts/analysis/aime_thinking_eval.py "$out" >"$out/eval.log" 2>&1
