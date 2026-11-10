#!/usr/bin/env bash
set -euo pipefail


########## Environment & Model ##########
export VERL_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl"

cd "${VERL_DIR}/scripts/hope"


########## Data Path & Config Path ##########
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/codecontests_checkers_filtered/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH:-"${VERL_DIR}/data/codecontests_checkers_filtered/valid.parquet"}
# Ray reward workers execute on both nodes. The local reward module enforces
# a node-wide limit of 8 executions, with no service URL or extra dependency.
export CUSTOM_REWARD_FUNCTION_PATH="${VERL_DIR}/examples/codecontests/local_reward.py"


########## Exp name settings ##########
export RUN_PREFIX=codecontests_checkers_filtered
export WANDB_TAGS='codecontests,bytedance_checker,filter'


########## Metric observation ##########
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true


########## Algorithm ##########
export ENABLE_REGRET_IS=false


########## Rollout ##########
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-32}
export ROLLOUT_N=8


########## Training ##########
export ACTOR_PP=${ACTOR_PP:-2}


########## CodeContests ##########
export CODECONTESTS_TESTLIB=${CODECONTESTS_TESTLIB:-"${VERL_DIR}/data/codecontestsplus_runtime/testlib.h"}

if [[ ! -f "${CODECONTESTS_TESTLIB}" ]]; then
    echo "Missing testlib.h; run python -m examples.bytedance_codecontests.setup_testlib" >&2
    exit 1
fi
command -v "${CXX:-g++}" >/dev/null
bash qwen3_30a3b_template.sh
