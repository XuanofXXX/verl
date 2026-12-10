#!/usr/bin/env bash
# Qwen3.5 math GRPO with score_centering, 2 Actor nodes and 2 rollout nodes.
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export ACTOR_NNODES=2 ROLLOUT_NNODES=2
export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export RUN_PREFIX=math_grpo_muon_64bs_score_centering WANDB_EXTRA_TAGS=score_centering

# Train on native routes. Captured rollout routes are used for diagnostics only.
export ROUTING_REPLAY_MODE=disabled ENABLE_ROLLOUT_ROUTING_REPLAY=true
export LOGPROB_DECOMPOSITION_INTERVAL=${LOGPROB_DECOMPOSITION_INTERVAL:-1}
export BYPASS_MODE=false ROLLOUT_RS=null
# The gradient uses the sampler's top-128 distribution and unfused Actor logits.
export POLICY_LOSS_MODE=score_centering ROLLOUT_IS=null
export ACTOR_TP=1 ENABLE_REGRET_IS=false ENABLE_RSPO=false

# Same data, rollout schedule and optimizer as math_grpo_a2r2_muon_64bs.sh.
export DATA=math NUM_WARMUP_BATCHES=1 ROLLOUT_MAX_NUM_SEQS=256
export SOFT_OVERLONG_PUNISHMENT=true FILTER_GROUPS_METRIC=reward FILTER_GROUPS_ENABLE=true
export MAX_RESPONSE_LENGTH=$((20 * 1024))
export PPO_MINI_BATCH_SIZE=16 PARAMETER_SYNC_STEP=4
export ACTOR_UPDATE_MAX_TOKEN_LEN_PER_GPU=14336
# Unfused old-policy entropy needs extra full-vocabulary buffers.
export LOG_PROB_MAX_TOKEN_LEN_PER_GPU=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-12288}

export ACTOR_OPTIMIZER=muon USE_LAYER_WISE_DISTRIBUTED_OPTIMIZER=true
export MUON_MATCH_ADAMW_UPDATE_RMS=false MUON_SCALE_MODE=spectral
export MUON_MOMENTUM=0.80 MUON_NESTEROV=true
export MUON_NUM_NS_STEPS=5 MUON_COEFFICIENT_TYPE=quintic
export MUON_SCALAR_OPTIMIZER=adam MUON_SPLIT_QKV=false
export ACTOR_LR=${ACTOR_LR:-1e-6} MUON_TP_MODE=${MUON_TP_MODE:-duplicated}

args=()
if [[ ${1:-} == --check ]]; then
    args+=(--check)
    shift
fi
args+=(
    "actor_rollout_ref.actor.optim.muon_extra_scale_factor=0.2"
    "actor_rollout_ref.model.use_fused_kernels=false"
    "++actor_rollout_ref.rollout.score_centering_topk=128"
    "++actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs=128"
    "actor_rollout_ref.rollout.logprobs_mode=processed_logprobs"
    "actor_rollout_ref.actor.entropy_from_logits_with_chunking=true"
    "actor_rollout_ref.actor.entropy_from_logits_chunk_size=2048"
)
exec bash "$VERL_DIR/scripts/hope/qwen35/run_qwen35.sh" "${args[@]}" "$@"
