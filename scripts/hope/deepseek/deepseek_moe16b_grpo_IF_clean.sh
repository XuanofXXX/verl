#!/usr/bin/env bash
# IF GRPO smoke test for the legacy DeepSeek MoE 16B chat model.
# First run conversion with convert_deepseek_moe16b_hf2mcore.sh.
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/

export RUN_PREFIX=IF
export MODEL_NAME=deepseek_moe16b
export TRUST_REMOTE_CODE=True
export MODEL_PATH=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/deepseek-ai/deepseek-moe-16b-chat
export DIST_CKPT_PATH=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/models/deepseek-moe-16b-chat-mcore-ep8

export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true

export NLTK_DATA="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/IFBench/nltk_data"

export TRAIN_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/data/ifeval_multi_constraints/iftrain_clean_25k.parquet"
export TEST_DATA_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/instruction_following_eval/ifeval.parquet,/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/instruction_following_eval/ifbench.parquet"
export CUSTOM_REWARD_FUNCTION_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/examples/reward_function/ifbench_ifeval_reward.py"
# The base model's native RoPE length is 4096. Leave room for chat-template
# tokens rather than using the Qwen experiment's 2k + 8k setting.
export MAX_PROMPT_LENGTH=2048
export MAX_RESPONSE_LENGTH=$((1024 * 8))
export ACTOR_PP=2
export ROLLOUT_GPU_MEM_UTIL=0.7

# # Keep the first remote run cheap; enlarge only after a complete update works.
# export TOTAL_TRAINING_STEPS=2
# export TRAIN_BATCH_SIZE=8
# export PPO_MINI_BATCH_SIZE=8
# export ROLLOUT_N=8
# export PPO_MICRO_BATCH_SIZE_PER_GPU=1
# export LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=1

bash qwen3_30a3b_template.sh
