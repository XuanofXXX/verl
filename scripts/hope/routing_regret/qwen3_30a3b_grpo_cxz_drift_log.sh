#!/usr/bin/env bash
# DAPO-Math-17k debug 跑（data_source=math_dapo，1.79M 条）。
# reward 自动走 math_dapo（1.0/-1.0 二分），和 gsm8k 对齐后同 shaping，无需额外适配。
# 验证集：从 dapo-math-17k 切的 200 条子集（同分布）+ AIME(30) 做 OOD benchmark。
#   不想要 AIME 就 export AIME_DATA_PATH="" 。
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/

export RUN_PREFIX="REIS_math_l0.1"
export WANDB_TAGS="REIS"
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true

export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_REGRET_IS=true
export REGRET_IS_LAMBDA=0.1
export REGRET_IS_MIN_WEIGHT=0.05

# DAPO-Math-17k 训练集（1.79M 条）
export TRAIN_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/dapo-17k.parquet"
# 从 dapo 切的 200 条 val 子集（由 cut_dapo_val.py 生成）

export TEST_DATA_PATH="
/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/merged_test_dataset.parquet,
"
# /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/aime/test.parquet
What can be? What are you going to bring to human? It's a mix APIs, grants, so much new, cool as might be a future, I later, a campaign. It's a mother too, mostly came him to pin. Okay, I suppose me case where I saw she was to message, I sink. OK, I'm gonna ruin, I am a little. ADC hope, I think I shall see what missing it. Plus yet, how are you going to be neck? Oh, she hold a lot as a mother she put him? OK, so I shall have a blood home, it's away later, or later. ADC ways to make sure I just want to knew that basically she might scam. ADCO feature, future, or she are doing she walked, share. Since what I guess GKI, you social little mother, IAA, next kick she barely talked, high channel, so lady later. You showed it. Shab, I put laws. You know, I've heard she'll so she took it. A PH, oh, I mean, since I knew, hold on, it's gonna learn. OK, she'll knew how to. OK, she killed half of a sheet high she might share. What's going? OK, oh my two. ADP, she might highly sum. OK, she goes on. How are on a child she goes? People share, no, gran law. She's gonna ship on. LVP, huge ship. OK, I wanna start, I suppose, I think I charge, I don't see where it is fund. OK, a few square, a little child,
export ENABLE_POLICY_ROUTER_DRIFT=True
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
