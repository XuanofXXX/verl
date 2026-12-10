#!/usr/bin/env bash
# run_afo /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/code_contests/qwen35/profiling.sh --num-workers 1
# The training judge executes generated Python locally. Use an isolated evaluation node.
set -euo pipefail
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
[[ "$VERL_DIR" == /* ]] || { echo "VERL_DIR must be an absolute path" >&2; exit 2; }

########## Profiling ##########
export MODEL_PATH=${MODEL_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"}
export ROLLOUT_N=${ROLLOUT_N:-16}                    # Samples per prompt
export PROFILE_CONCURRENCY=${PROFILE_CONCURRENCY:-16}  # Concurrent prompts

########## vLLM rollout (one 8-GPU node) ##########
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
export PROFILE_OUTPUT_DIR=${PROFILE_OUTPUT_DIR:-"${VERL_OUTPUT_DIR:-$VERL_DIR/output}/reward_profiling/codecontests_${run_id}"}

########## Environment & data ##########
export PATH="$VERL_DIR/.venv/bin:$PATH"
export PYTHONPATH="$VERL_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${CODECONTESTS_DATA_DIR:-$VERL_DIR/data/codecontests_checkers_filtered_quarantine_20261022}/train.parquet"}
export CODECONTESTS_TESTLIB=${CODECONTESTS_TESTLIB:-"$VERL_DIR/data/codecontestsplus_runtime/testlib.h"}
[[ "$CODECONTESTS_TESTLIB" == /* ]] || { echo "CODECONTESTS_TESTLIB must be an absolute path" >&2; exit 2; }

exec "$VERL_DIR/.venv/bin/python" -u "$VERL_DIR/scripts/hope/reward_profiling.py" codecontests "$@"
