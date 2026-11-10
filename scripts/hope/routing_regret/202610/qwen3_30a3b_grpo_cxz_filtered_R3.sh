#!/usr/bin/env bash
# DAPO-Math-17k 过滤版（去掉初始 policy 8/8 全对的 1728 道饱和题，见 data/dapo_filter/REPORT.md）。
# 评测配置：Qwen3-30B-A3B-Instruct-2507 初始 policy, n=8, temp=1.0, 预算 8192（与训练一致）。
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/

export RUN_PREFIX="REIS_math_l0.1_filtered"
export WANDB_TAGS="REIS"
export ROUTING_REPLAY_MODE=R3
export ENABLE_ROLLOUT_ROUTING_REPLAY=true

export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_REGRET_IS=false
export REGRET_IS_LAMBDA=0.1
export REGRET_IS_MIN_WEIGHT=0.05

# 过滤后训练集（16189 题，去 1728 道 8/8 饱和题）
export TRAIN_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/dapo_filter/dapo-17k_filtered_no8of8.parquet"

export TEST_DATA_PATH="
/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/merged_test_dataset.parquet,
"

export ENABLE_POLICY_ROUTER_DRIFT=True
export MAX_PROMPT_LENGTH=2048
export MAX_RESPONSE_LENGTH=$((1024 * 10))
export ACTOR_PP=2

bash qwen3_30a3b_template.sh
