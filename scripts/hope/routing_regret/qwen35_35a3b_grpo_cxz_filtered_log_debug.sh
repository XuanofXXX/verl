#!/usr/bin/env bash
# Qwen3.5-35B-A3B GRPO，使用 DAPO-Math-17k 过滤版（见 data/dapo_filter/REPORT.md）。
# 数据过滤依据：Qwen3-30B-A3B-Instruct-2507, n=8, temp=1.0, 预算 8192；
# 去掉该 policy 8/8 全对的 1728 道题，并非按当前 Qwen3.5 policy 重新过滤。
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/

export RUN_PREFIX="log_debug_math_filtered"
export MODEL_NAME="qwen35_35b_a3b"
export WANDB_TAGS="qwen35_35b_a3b,math_filtered"
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true

export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_REGRET_IS=false
export REGRET_IS_LAMBDA=0.1
export REGRET_IS_MIN_WEIGHT=0.05

# 过滤后训练集（16189 题，去 1728 道 8/8 饱和题）
export TRAIN_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/dapo_filter/dapo-17k_filtered_no8of8.parquet"

export TEST_DATA_PATH="
/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/merged_test_dataset.parquet
"

export MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"
# 空路径让模板通过 Megatron Bridge 直接加载上述 HF 权重。
export DIST_CKPT_PATH=""

export ENABLE_POLICY_ROUTER_DRIFT=true
export MAX_PROMPT_LENGTH=2048
export MAX_RESPONSE_LENGTH=$((1024 * 10))
export ACTOR_PP=2

bash qwen3_30a3b_template.sh
