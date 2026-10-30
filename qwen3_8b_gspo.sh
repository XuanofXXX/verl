
# env_path='/usr'
# export PATH="${env_path}/bin:$PATH"
# export CUDA_HOME=/usr/local/cuda
# export LD_LIBRARY_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}
# export CUDNN_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn
# export CPLUS_INCLUDE_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn/include

# export CUDA_HOME=/usr/local/cuda
# export PATH=$CUDA_HOME/bin:$PATH
# export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
# export LIBRARY_PATH=$CUDA_HOME/lib64:$LIBRARY_PATH
# export CPATH=$CUDA_HOME/include:$CPATH
# source /opt/rh/devtoolset-8/enable
# export LD_LIBRARY_PATH=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/zhangwei/envs/py310_verl_cu122/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
# cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/project/verl

# export PYTHONPATH=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/project/verl:$PYTHONPATH
NNODES=1

# 设置环境变量禁用 Redis
# export NUMEXPR_MAX_THREADS=48

# export CUDA_DEVICE_MAX_CONNECTIONS=1   # For megatron communication/computation overlapping
export HYDRA_FULL_ERROR=1
# export NCCL_PROTO="simple"
# export NCCL_DEBUG=TRACE
# export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:256
# export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128 #减少内存碎片

cd /cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/chenxinzhu/espo/verl
model_name=qwen3_8b
RUN_NAME=${model_name}_gspo_20251209
exp_name=$RUN_NAME
project_name=Dense_RL

adv_estimator=grpo
# policy_loss_mode="vanilla"
policy_loss_mode="gspo"

kl_coef=0.0
use_kl_in_reward=False
use_kl_loss=True
kl_loss_coef=0.1

#clip setting
#grpo
# clip_ratio_low=0.2
# clip_ratio_high=0.2
# clip_ratio_c=3.0
#gspo
clip_ratio_low=0.0003
clip_ratio_high=0.0004


train_prompt_bsz=128 #256->128
n_resp_per_prompt=8 #降低rollout num 16->8

BASE_DIR=/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/chenxinzhu/project
WORKING_DIR=/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/chenxinzhu/project/verl
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}

# NNODES=${NNODES:-16}
# NNODES=${NNODES:-1}

# Paths
CONFIG_PATH=${BASE_DIR}/verl/verl/trainer/config
RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
# MODEL_PATH=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B
# MODEL_PATH=/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B
MODEL_PATH=/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/banma_aigc/model/huggingface.co/Qwen/Qwen3-8B
CKPTS_DIR=${BASE_DIR}/output/${exp_name}/checkpoint
export TENSORBOARD_DIR="${BASE_DIR}/output/${exp_name}/tensorboard_logs"
ROLLOUT_DATA_DIR=${BASE_DIR}/output/${exp_name}/rollout_data
VAL_DATA_DIR=${BASE_DIR}/output/${exp_name}/val_data
LOG_DIR=${BASE_DIR}/output/${exp_name}/log.txt
# export TORCH_NCCL_TRACE_BUFFER_SIZE=1024
TRAIN_FILE="/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/chenxinzhu/project/data_unify/rl_think_train_12k.parquet"
TEST_FILE=/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/chenxinzhu/project/data_unify/rl_think_test_1k.parquet
# 并行参数
# DIST_CKPT_PATH=/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/chenxinzhu/model/Qwen3-30B-A3B-Instruct-2507-mcore
# DIST_CKPT_PATH=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/fanhuichuan/output/Qwen3-30B-A3B-mcore-verl
# use_dist_checkpointing=True
# pipeline_model_parallel_size=1
tensor_model_parallel_size=2
# expert_model_parallel_size=8
# context_parallel_size=2 #decoder world_size (16) is not divisible by expert_tensor_model_pipeline_parallel size (64)


max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 8)) #8k->4k->8k
# ppo_max_token_len_per_gpu=$(((max_prompt_length + max_response_length + 512)/context_parallel_size))
ppo_max_token_len_per_gpu=$(((max_prompt_length + max_response_length + 512)))
max_num_batched_tokens=$(((max_prompt_length + max_response_length + 512)))
actor_lr=5e-7
ppo_micro_batch_size_per_gpu=2 #2->1
log_prob_micro_batch_size_per_gpu=2 #4->2->1

test_freq=10

custom_reward_function_path="/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/chenxinzhu/project/training/reward_func.py"
set -euxo pipefail

num_gpus=$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader | wc -l)
# # 主节点启动
# ray start --head \
#     --num-gpus=$num_gpus \
#     --node-ip-address=$head_hostname \
#     --port=$port \
#     --disable-usage-stats

# echo "Ray head node started"
# echo "time: $(date)"

# 添加调试信息
# echo "Checking Ray status..."
# sleep 5
# ray status || true
# ray list-nodes || true

# 等待Ray集群完全启动
# sleep 30
# echo "Submit job..."
# --runtime-env="${RUNTIME_ENV}" \
# # 在主节点上运行处理脚本
#     data.val_files="${TEST_FILE}" \


# actor_rollout_ref.actor.calculate_entropy=True \
# actor_rollout_ref.actor.policy_loss.loss_mode=${policy_loss_mode} \
# +data.apply_chat_template_kwargs={"enable_thinking":True} \
# actor_rollout_ref.nccl_timeout=4000 \
# export CUDA_VISIBLE_DEVICES=4,5,6,7
HYDRA_FULL_ERROR=1 python3 -m verl.trainer.main_ppo --config-path=${CONFIG_PATH} \
    --config-name='ppo_trainer.yaml' \
data.shuffle=True \
data.enable_thinking=True \
actor_rollout_ref.actor.calculate_entropy=True \
actor_rollout_ref.actor.policy_loss.loss_mode=${policy_loss_mode} \
data.train_files="${TRAIN_FILE}" \
data.val_files="${TEST_FILE}" \
data.prompt_key=prompt \
data.truncation='left' \
data.max_prompt_length=${max_prompt_length} \
data.max_response_length=${max_response_length} \
actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens} \
data.train_batch_size=${train_prompt_bsz} \
data.filter_overlong_prompts=True \
algorithm.adv_estimator=${adv_estimator} \
algorithm.kl_ctrl.kl_coef=${kl_coef} \
algorithm.use_kl_in_reward=${use_kl_in_reward} \
actor_rollout_ref.model.path="${MODEL_PATH}" \
actor_rollout_ref.actor.optim.lr=${actor_lr} \
actor_rollout_ref.actor.optim.lr_warmup_steps=20 \
actor_rollout_ref.actor.ppo_mini_batch_size=64 \
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu} \
actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
actor_rollout_ref.actor.entropy_coeff=0 \
actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ppo_max_token_len_per_gpu} \
actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
actor_rollout_ref.ref.ulysses_sequence_parallel_size=1 \
actor_rollout_ref.rollout.enable_chunked_prefill=True \
actor_rollout_ref.model.enable_gradient_checkpointing=True \
actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu} \
actor_rollout_ref.rollout.tensor_model_parallel_size=${tensor_model_parallel_size} \
actor_rollout_ref.rollout.mode=sync \
actor_rollout_ref.rollout.name=vllm \
actor_rollout_ref.rollout.gpu_memory_utilization=0.80 \
actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
actor_rollout_ref.rollout.val_kwargs.do_sample=True \
actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
actor_rollout_ref.rollout.val_kwargs.n=8 \
actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu} \
custom_reward_function.path="${custom_reward_function_path}" \
trainer.critic_warmup=0 \
trainer.logger=['console','tensorboard'] \
trainer.project_name="${project_name}" \
trainer.experiment_name="${exp_name}" \
trainer.n_gpus_per_node=8 \
trainer.nnodes="${NNODES}" \
trainer.val_before_train=False \
trainer.test_freq="${test_freq}" \
trainer.save_freq=20 \
trainer.total_epochs=2 \
+trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}" \
+trainer.validation_data_dir="${VAL_DATA_DIR}" \
trainer.default_local_dir="${CKPTS_DIR}" \
trainer.resume_mode=auto
# > log.txt 2>&1

# else
#     # 工作节点连接到主节点
#     num_gpus=$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader | wc -l)
#     ray start --address="${master_addr}" \
#         --num-gpus=$num_gpus

#     echo "Ray worker node started"
#     echo "time: $(date)"

# fi

# 添加更多调试信息
# netstat -tunlp | grep -E "23450|6379|8076" || true
# ps aux | grep ray || true

# 保持进程运行以便查看日志
# tail -f /dev/null
# echo "DONE"
# ray stop
sleep 10
echo "FINISH"
