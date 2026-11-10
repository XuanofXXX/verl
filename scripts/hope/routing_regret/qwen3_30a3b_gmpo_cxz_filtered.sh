#!/usr/bin/env bash
# DAPO-Math-17k 过滤版（去掉初始 policy 8/8 全对的 1728 道饱和题，见 data/dapo_filter/REPORT.md）。
# 评测配置：Qwen3-30B-A3B-Instruct-2507 初始 policy, n=8, temp=1.0, 预算 8192（与训练一致）。
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/

export RUN_PREFIX="filterd_gmpo"
export WANDB_TAGS="REIS"
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true

# 过滤后训练集（16189 题，去 1728 道 8/8 饱和题）
export TRAIN_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/dapo_filter/dapo-17k_filtered_no8of8.parquet"

export TEST_DATA_PATH="
/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/merged_test_dataset.parquet,
"

export POLICY_LOSS_MODE="geo_mean"
export CLIP_RATIO_LOW="0.4"
export CLIP_RATIO_HIGH="0.4"

# RSPO is a soft router adjustment. Keep Megatron's native current routing and
# use rollout capture only to identify the old activated experts.
# export ENABLE_RSPO="true"
# export RSPO_GAMMA_MIN="0.8"

export ENABLE_POLICY_ROUTER_DRIFT=True
export MAX_PROMPT_LENGTH=2048
export MAX_RESPONSE_LENGTH=$((1024 * 10))
export ACTOR_PP=2

bash qwen3_30a3b_template.sh
