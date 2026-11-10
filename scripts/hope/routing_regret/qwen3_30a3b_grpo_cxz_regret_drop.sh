#!/usr/bin/env bash
# DAPO-Math-17k debug 跑（data_source=math_dapo，1.79M 条）。
# reward 自动走 math_dapo（1.0/-1.0 二分），和 gsm8k 对齐后同 shaping，无需额外适配。
# 验证集：从 dapo-math-17k 切的 200 条子集（同分布）+ AIME(30) 做 OOD benchmark。
#   不想要 AIME 就 export AIME_DATA_PATH="" 。
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/

export RUN_PREFIX="REIS_math_l0.1_drop"
export WANDB_TAGS="REIS"
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true

export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_REPLAY_TOKEN_DROPOUT=true
# 仅当 mismatch 的 MoE 层占比超过该比例才 drop 该 token（0.0=任意一层不一致就 drop，
# 在 48 层全 MoE 上会 drop ~98% token）。实测单层 mismatch 率 ~22%，按二项分布
# token 的 mismatch 层占比集中在 0.22 附近：阈值 0.5 ≈ 不 drop 任何 token，
# 0.3 ≈ drop 9%。先用 0.3，跑起来后看 actor/token_dropout/mean_layer_mismatch_ratio
# 的实际分布再调。
export TOKEN_DROPOUT_MAX_LAYER_MISMATCH_RATIO=0.3

export REGRET_IS_LAMBDA=0.1
export REGRET_IS_MIN_WEIGHT=0.05

# DAPO-Math-17k 训练集（1.79M 条）
export TRAIN_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/dapo-17k.parquet"
# 从 dapo 切的 200 条 val 子集（由 cut_dapo_val.py 生成）

export TEST_DATA_PATH="
/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/merged_test_dataset.parquet,
"
# /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/aime/test.parquet

export MAX_PROMPT_LENGTH=2048
export MAX_RESPONSE_LENGTH=$((1024 * 8))
export ACTOR_PP=2
# export LOAD_BALANCE_TYPE="global_sym_kl_aux_loss"
# export MOE_AUX_LOSS_COEFF=0.001
# export MOE_SYM_KL_BETA=0.7

# export PPO_MICRO_BATCH_SIZE_PER_GPU=1
# export LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=1
# 额外 OOD benchmark；设为空串则只评估 dapo val 子集
# export AIME_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/aime/test.parquet"

# 1.79M 太大，debug 只跑 30 步看 timing / 指标；正式训练删掉这行用默认 50000。
# export TOTAL_TRAINING_STEPS=30

bash qwen3_30a3b_template.sh
