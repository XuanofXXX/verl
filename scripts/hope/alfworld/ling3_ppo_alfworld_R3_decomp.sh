#!/usr/bin/env bash
# Ling-3.0-tiny: V1 Megatron actor/critic + standalone vLLM, ALFWorld PPO/GAE.
# Submit from scripts/hope: bash run.sh alfworld/ling3_ppo_alfworld_R3_decomp.sh
# First validate: bash alfworld/ling3_ppo_alfworld_R3_decomp.sh --check
set -euo pipefail


########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export MODEL_PATH=${MODEL_PATH:-"${VERL_DIR}/models/inclusionAI/Ling-3.0-tiny"}
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_ISOLATE_TRITON_CACHE=1

if [[ ${1:-} == --check ]]; then
    exec "${VERL_DIR}/.venv/bin/python" -m verl.models.ling3.checkpoint --model "${MODEL_PATH}" --bridge
fi
cd "${VERL_DIR}/scripts/hope"


########## Data Path & Config Path ##########
export VERL_CONFIG_PATH="${VERL_DIR}/verl/trainer/config"
export VERL_CONFIG_NAME=ppo_alfworld_trainer.yaml
export CUSTOM_REWARD_FUNCTION_PATH=""
# Shared absolute game paths are stored in these Parquet files.
export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"${VERL_DIR}/data/alfworld/train.parquet"}
export TEST_DATA_PATH=${TEST_DATA_PATH-"${VERL_DIR}/data/alfworld/valid_seen.parquet,${VERL_DIR}/data/alfworld/valid_unseen.parquet"}
export MODEL_NAME=ling3_tiny
export DIST_CKPT_PATH=""
export TRUST_REMOTE_CODE=True


########## Exp name settings ##########
export RUN_PREFIX=ling3_alfworld_ppo_R3_decomp
export WANDB_TAGS="ling3_tiny,alfworld,ppo_no_kl,gae,sync,R3,logprob_decomp"


########## Metric observation ##########
export ROUTING_REPLAY_MODE=R3
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_POLICY_ROUTER_DRIFT=true
# 0 disables; N records every N trainer steps. Each sample adds two no-grad
# actor passes after the PPO update (native and R3), logged under r3_logprob/*.
export LOGPROB_DECOMPOSITION_INTERVAL=${LOGPROB_DECOMPOSITION_INTERVAL:-1}
# Independent module lists; [] disables one family. No attention metrics by default.
export PARAMETER_METRICS_INTERVAL=1
export PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export GRADIENT_METRICS_INCLUDE=${GRADIENT_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
export HIDDEN_STATE_METRICS_INTERVAL=${HIDDEN_STATE_METRICS_INTERVAL:-${PARAMETER_METRICS_INTERVAL}}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}

########## Algorithm ##########
export ADV_ESTIMATOR=gae
export GAE_GAMMA=${GAE_GAMMA:-1.0}
export GAE_LAMBDA=${GAE_LAMBDA:-1.0}
export CRITIC_LR=${CRITIC_LR:-1e-5}
export POLICY_LOSS_MODE=vanilla
export USE_KL_IN_REWARD=false
export USE_KL_LOSS=false
export KL_COEF=0
export KL_LOSS_COEF=0
export ENABLE_REGRET_IS=false
export ENABLE_RSPO=false
export BYPASS_MODE=false


########## Rollout ##########
# ALFWorld requires a single action per turn; disable reasoning.
export ENABLE_THINKING=false
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
# Includes generated actions and intervening observations; default agent: 50 turns, 128 tokens/action.
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
# Match the GRPO baseline's sample count; GAE also supports ROLLOUT_N=1.
export ROLLOUT_N=${ROLLOUT_N:-16}
# Equal-reward groups still train the value function and can have nonzero GAE.
export FILTER_GROUPS_ENABLE=${FILTER_GROUPS_ENABLE:-false}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.8}


########## Training ##########
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-500}
export VAL_BEFORE_TRAIN=false
export TEST_FREQ=${TEST_FREQ:-15}
export TRAINER_MODE=sync
export ACTOR_TP=2
export ACTOR_PP=1
export ACTOR_CP=8
export ACTOR_EP=8
export ACTOR_ETP=1
export ROLLOUT_TP=1
export ROLLOUT_DP=1
export ROLLOUT_EP=1
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH))}

unset E2B_API_KEY
if (( PPO_MINI_BATCH_SIZE <= 0 || TRAIN_BATCH_SIZE < PPO_MINI_BATCH_SIZE || TRAIN_BATCH_SIZE % PPO_MINI_BATCH_SIZE )); then
    echo "TRAIN_BATCH_SIZE must be a positive multiple of PPO_MINI_BATCH_SIZE" >&2
    exit 1
fi

# A separate critic loads the same HF backbone with a fresh scalar value head.
# Colocated Megatron engines share process groups, so their parallelism must match.
# V1 uses ppo_infer_max_token_len_per_gpu for both critic inference and training.
# Keep routing replay on the actor; the critic learns with its own native routes.
bash qwen3_30a3b_template.sh \
    "algorithm.gamma=${GAE_GAMMA}" \
    "algorithm.lam=${GAE_LAMBDA}" \
    critic.enable=true \
    'critic.model.path=${actor_rollout_ref.model.path}' \
    'critic.model.trust_remote_code=${actor_rollout_ref.model.trust_remote_code}' \
    critic.model.use_remove_padding=true \
    critic.model.use_fused_kernels=false \
    "critic.optim.lr=${CRITIC_LR}" \
    'critic.ppo_mini_batch_size=${actor_rollout_ref.actor.ppo_mini_batch_size}' \
    'critic.ppo_micro_batch_size_per_gpu=${actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu}' \
    critic.use_dynamic_bsz=true \
    'critic.ppo_max_token_len_per_gpu=${actor_rollout_ref.actor.ppo_max_token_len_per_gpu}' \
    'critic.forward_max_token_len_per_gpu=${critic.ppo_max_token_len_per_gpu}' \
    '+critic.ppo_infer_max_token_len_per_gpu=${critic.ppo_max_token_len_per_gpu}' \
    'critic.megatron.tensor_model_parallel_size=${actor_rollout_ref.actor.megatron.tensor_model_parallel_size}' \
    'critic.megatron.pipeline_model_parallel_size=${actor_rollout_ref.actor.megatron.pipeline_model_parallel_size}' \
    'critic.megatron.virtual_pipeline_model_parallel_size=${actor_rollout_ref.actor.megatron.virtual_pipeline_model_parallel_size}' \
    'critic.megatron.context_parallel_size=${actor_rollout_ref.actor.megatron.context_parallel_size}' \
    'critic.megatron.expert_model_parallel_size=${actor_rollout_ref.actor.megatron.expert_model_parallel_size}' \
    'critic.megatron.expert_tensor_parallel_size=${actor_rollout_ref.actor.megatron.expert_tensor_parallel_size}' \
    'critic.megatron.sequence_parallel=${actor_rollout_ref.actor.megatron.sequence_parallel}' \
    critic.megatron.param_offload=true \
    critic.megatron.optimizer_offload=true \
    critic.megatron.use_mbridge=true \
    critic.megatron.use_dist_checkpointing=false \
    critic.megatron.dist_checkpointing_path=null \
    critic.megatron.router_replay.mode=disabled \
    critic.megatron.override_transformer_config.recompute_granularity=full \
    critic.megatron.override_transformer_config.recompute_method=block \
    critic.megatron.override_transformer_config.recompute_num_layers=32 \
    "actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval=${LOGPROB_DECOMPOSITION_INTERVAL}" \
    actor_rollout_ref.rollout.calculate_log_probs=true \
    algorithm.rollout_correction.bypass_mode=false \
    "$@"
