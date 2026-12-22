#!/usr/bin/env bash
# Qwen3.5 math GRPO with bypass PPO or REINFORCE + token TIS (2 actor + 2 rollout).
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export ACTOR_NNODES=2 ROLLOUT_NNODES=2
export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export ROUTING_REPLAY_MODE=disabled
export RUN_PREFIX=math_grpo_muon_64bs_bypass
export WANDB_EXTRA_TAGS=bypass

# PPO clips current / rollout directly. Only REINFORCE applies the detached TIS weights.
export BYPASS_MODE=true
export POLICY_LOSS_MODE=bypass_mode
export ROLLOUT_CORR_LOSS_TYPE=${ROLLOUT_CORR_LOSS_TYPE:-ppo_clip}
if [[ $ROLLOUT_CORR_LOSS_TYPE == reinforce ]]; then
    export RUN_PREFIX="${RUN_PREFIX}_tis"
    export WANDB_EXTRA_TAGS=bypass,tis,reinforce
fi
export ROLLOUT_IS=token ROLLOUT_RS=null
export ROLLOUT_IS_THRESHOLD=${ROLLOUT_IS_THRESHOLD:-2.0} 
export ROLLOUT_IS_BATCH_NORMALIZE=false

export DATA=math
export NUM_WARMUP_BATCHES=10
export PRECOMPUTE_OLD_LOG_PROBS=false
export ROLLOUT_MAX_NUM_SEQS=256

export FILTER_GROUPS_ENABLE=true
# Allow up to 32 uniform-reward groups to be replaced per 16-prompt step.
export FILTER_GROUPS_MAX_FILTERED_PROMPTS_PER_STEP=${FILTER_GROUPS_MAX_FILTERED_PROMPTS_PER_STEP:-32}
export MAX_RESPONSE_LENGTH=$((32 * 1024))

export PPO_MINI_BATCH_SIZE=8
export PARAMETER_SYNC_STEP=2
export LOGPROB_DECOMPOSITION_INTERVAL=1
export ACTOR_CP=4


########## Optimizer ##########
export ACTOR_OPTIMIZER=muon
export USE_LAYER_WISE_DISTRIBUTED_OPTIMIZER=true
# MiniMax M4 §2.3 scales each matrix by 0.2 * sqrt(max(rows, cols)).
export MUON_MATCH_ADAMW_UPDATE_RMS=false
export MUON_SCALE_MODE=spectral
MUON_EXTRA_SCALE_FACTOR=0.2
# Try the M4 online distillation momentum settings (§6.3.3) in async GRPO.
export MUON_MOMENTUM=0.80
export MUON_NESTEROV=true
# Keep the existing kernel and matrix layout. M4 uses custom coefficients and per-head splits.
export MUON_NUM_NS_STEPS=5
export MUON_COEFFICIENT_TYPE=quintic
export MUON_SCALAR_OPTIMIZER=adam
export MUON_SPLIT_QKV=false
export ACTOR_LR=${ACTOR_LR:-1e-6}
export MUON_TP_MODE=${MUON_TP_MODE:-duplicated}


args=()
# Opt in after inspecting the benchmark. Propagate the shared path to Ray workers.
# tuned_args=()
# if [[ -n ${VLLM_TUNED_CONFIG_FOLDER:-} ]]; then
#     [[ -d "$VLLM_TUNED_CONFIG_FOLDER" ]] || { echo "Missing MoE config directory: $VLLM_TUNED_CONFIG_FOLDER" >&2; exit 1; }
#     tuned_args+=("++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_TUNED_CONFIG_FOLDER='${VLLM_TUNED_CONFIG_FOLDER}'")
# fi

if [[ ${1:-} == --check ]]; then
    args+=(--check)
    shift
else
    nsys --version
fi
# V1 reads the correction settings from the Actor policy loss during bypass.
args+=('+actor_rollout_ref.actor.policy_loss.rollout_correction=${algorithm.rollout_correction}')
args+=(actor_rollout_ref.actor.calculate_entropy=true)
args+=("actor_rollout_ref.actor.optim.muon_extra_scale_factor=${MUON_EXTRA_SCALE_FACTOR}")
exec bash "$VERL_DIR/scripts/hope/qwen35/run_qwen35.sh" "${args[@]}" "$@"
