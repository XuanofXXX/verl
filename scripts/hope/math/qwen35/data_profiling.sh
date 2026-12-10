#!/usr/bin/env bash
# run_afo /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/math/qwen35/data_profiling.sh --num-workers 1
set -euo pipefail
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
[[ "$VERL_DIR" == /* ]] || { echo "VERL_DIR must be an absolute path" >&2; exit 2; }

########## Profiling ##########
export MODEL_PATH=${MODEL_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"}
export ROLLOUT_N=${ROLLOUT_N:-16}                    # Total attempts required to remove a prompt
export PROFILE_INITIAL_SAMPLES=${PROFILE_INITIAL_SAMPLES:-4}  # Only perfect prompts get the remaining attempts
export PROFILE_CONCURRENCY=${PROFILE_CONCURRENCY:-96}  # Concurrent prompts per server

# Set PROFILE_BASE_URL to one or more comma-separated vLLM endpoints (optional /v1).
# PROFILE_SERVED_MODEL defaults to the last component of MODEL_PATH.
export PROFILE_BASE_URL=${PROFILE_BASE_URL:-}

########## Local vLLM rollout (ignored when PROFILE_BASE_URL is set) ##########
export ROLLOUT_TP=${ROLLOUT_TP:-4}
export ROLLOUT_DP=${ROLLOUT_DP:-2}
export ROLLOUT_EP=${ROLLOUT_EP:-auto}  # MoE: TP * DP = 8. Dense: 1.
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.9}
export ROLLOUT_MAX_NUM_SEQS=${ROLLOUT_MAX_NUM_SEQS:-384}
export ROLLOUT_SCHEDULING_POLICY=${ROLLOUT_SCHEDULING_POLICY:-priority}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}

# Set PROFILE_OUTPUT_DIR to an existing run directory to resume.
run_id=${AFO_APPID:-$(date +%Y%m%d_%H%M%S)}
export PROFILE_OUTPUT_DIR=${PROFILE_OUTPUT_DIR:-"${VERL_OUTPUT_DIR:-$VERL_DIR/output}/reward_profiling/math_${run_id}"}

########## Environment & data ##########
export PATH="$VERL_DIR/.venv/bin:$PATH"
export PYTHONPATH="$VERL_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/dapo-17k.parquet"}

exec "$VERL_DIR/.venv/bin/python" -u "$VERL_DIR/scripts/hope/reward_profiling.py" math "$@"
