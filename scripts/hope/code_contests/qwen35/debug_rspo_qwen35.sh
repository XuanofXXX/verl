#!/usr/bin/env bash
set -euo pipefail


########## Environment & Model ##########
# Hope may stage this script outside the checkout; use the shared path like existing experiments.
export VERL_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl"

cd "${VERL_DIR}/scripts/hope"


########## Data Path & Config Path ##########
export MODEL_NAME="qwen35_35b_a3b"
export MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"
# Load HF weights through Megatron Bridge instead of the template's Qwen3 MCore checkpoint.
export DIST_CKPT_PATH=""
export VERL_CONFIG_PATH="${VERL_DIR}/verl/trainer/config"
export VERL_CONFIG_NAME="ppo_codecontests_checkers_multiturn_qwen35.yaml"
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/codecontests_checkers_multiturn_filtered_20261013_timelimit/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH-"${VERL_DIR}/data/codecontests_checkers_multiturn_filtered_20261013_timelimit/valid.parquet"}
export CUSTOM_REWARD_FUNCTION_PATH=${CUSTOM_REWARD_FUNCTION_PATH:-"${VERL_DIR}/examples/codecontests/multiturn_reward.py"}
export RUNTIME_ENV="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/verl/trainer/runtime_env_debug.yaml"


########## Exp name settings ##########
export RUN_PREFIX=debug_cc_multiturn_filtered
export WANDB_TAGS='qwen35_35b_a3b,codecontests,multiturn,bytedance_checker,validator_filtered,rspo'


########## Metric observation ##########
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true


########## Algorithm ##########
# The YAML selects ToolAgentLoop and the public-test execution tool.
# The shared template supplies the existing cluster and Megatron settings.
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=geo_mean
export CLIP_RATIO_LOW=0.4
export CLIP_RATIO_HIGH=0.4
export ENABLE_RSPO=true
export RSPO_GAMMA_MIN=${RSPO_GAMMA_MIN:-0.8}
export ENABLE_REGRET_IS=false


########## Rollout ##########
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
# Shared by ALL assistant turns and tool feedback, not a per-turn allowance.
# Match the validated 20K GRPO run; 40K also raises the dynamic token budget and OOMs at CP=2.
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-$((1024 * 20))}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
export ROLLOUT_N=8


########## Training ##########
export ACTOR_PP=2
export ACTOR_CP=2 # 1 disables context parallelism; shared by actor and ref.
export VERL_WEIGHT_SYNC_VERIFY=1
# Dynamic batching multiplies this per-rank budget by CP. Divide here so
# enabling CP splits the existing token budget instead of enlarging batches.
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((( (MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * ${PPO_MICRO_BATCH_SIZE_PER_GPU:-1} + ACTOR_CP - 1) / ACTOR_CP))}


########## CodeContests ##########
export CODECONTESTS_LOCAL_CONCURRENCY=128
export CODECONTESTS_TESTLIB=${CODECONTESTS_TESTLIB:-"${VERL_DIR}/data/codecontestsplus_runtime/testlib.h"}

if [[ ! -f "${CODECONTESTS_TESTLIB}" ]]; then
    echo "Missing testlib.h; run python -m examples.bytedance_codecontests.setup_testlib" >&2
    exit 1
fi
command -v "${CXX:-g++}" >/dev/null
for data_file in "${TRAIN_DATA_PATH}" "${TEST_DATA_PATH}"; do
    [[ -f "${data_file}" ]] || { echo "Missing filtered data: ${data_file}" >&2; exit 1; }
done
bash qwen3_30a3b_template.sh
