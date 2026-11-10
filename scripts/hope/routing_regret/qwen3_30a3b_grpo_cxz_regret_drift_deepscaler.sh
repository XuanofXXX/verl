#!/usr/bin/env bash
# DeepScaleR-Preview-Dataset (38.9k 条，去重后) 训练跑。
# 数据由 examples/data_preprocess/deepscaler_to_parquet.py 从 deepscaler.json 转换，
# data_source=math_dapo，reward 走 math_dapo（1.0/-1.0 二分），与 dapo 完全同路径，无需适配。
# 验证集：沿用 merged_test_dataset.parquet；如需同分布 val 可在 TEST_DATA_PATH 里加
#   data/deepscaler/val.parquet（从 deepscaler 切的 200 条子集）。
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/

export RUN_PREFIX="deepscaler"
export WANDB_TAGS="REIS"
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true

export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_REGRET_IS=false
export REGRET_IS_LAMBDA=0.1
export REGRET_IS_MIN_WEIGHT=0.05

# DeepScaleR 训练集（去重后 38.9k 条）
export TRAIN_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/deepscaler/train.parquet"

export TEST_DATA_PATH="
/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/merged_test_dataset.parquet,
/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/deepscaler/val.parquet,
"

export MAX_PROMPT_LENGTH=2048
export MAX_RESPONSE_LENGTH=$((1024 * 8))
export ACTOR_PP=2

# 38.9k @ batch 256 ≈ 150+ epoch... 实际是 500 步只采 128k 条；正式训练按需调整
# export TOTAL_TRAINING_STEPS=30

bash qwen3_30a3b_template.sh
