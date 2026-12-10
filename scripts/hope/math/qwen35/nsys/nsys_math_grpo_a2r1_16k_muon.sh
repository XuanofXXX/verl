#!/usr/bin/env bash
# Submit with 3 workers. Reports go to <experiment>/nsys/actor_rank<R>_<PID>.nsys-rep.
set -euo pipefail
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export ACTOR_NNODES=2 ROLLOUT_NNODES=1
export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export ROUTING_REPLAY_MODE=disabled
export RUN_PREFIX=nsys_math_grpo_a2r1_R3_16k

export NUM_WARMUP_BATCHES=2
export ROLLOUT_MAX_NUM_SEQS=256
# Keep explicit shared budgets (including auto) and the existing log-prob budget.
if [[ -z ${PPO_MAX_TOKEN_LEN_PER_GPU:-} ]]; then
    export ACTOR_UPDATE_MAX_TOKEN_LEN_PER_GPU=${ACTOR_UPDATE_MAX_TOKEN_LEN_PER_GPU:-14336}
fi
# Both experiments measure route drift, including the non-replay baseline.
export ENABLE_ROLLOUT_ROUTING_REPLAY=true ENABLE_ROUTING_DRIFT_METRIC=true

export VERL_GRAD_TRACE=1 RAY_DEDUP_LOGS=0
export FLA_CACHE_MODE=full
export FLA_CONFIG_DIR="${VERL_DIR}/scripts/hope/runtime_cache/fla_configs/a100"

export DEBUG=1
export FILTER_GROUPS_ENABLE=false
export MUON_OVERLAP_GRAD_REDUCE=1
export MUON_GRAD_BUCKET_SIZE=268435456
export VERL_DEEPEP_FUSED_MULTIHOT=1
export ACTOR_NSYS_STEP=5
export ACTOR_NSYS_LOCAL=0
export ACTOR_NSYS_RANKS='[0,2,8,10]'

########## Optimizer ##########
export PRECOMPUTE_OLD_LOG_PROBS=${PRECOMPUTE_OLD_LOG_PROBS:-true}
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
tuned_args=()
# LayerWise plans its layout before DDP chooses a default bucket size.
# Supply an explicit element count so the overlap experiment can issue multiple reductions.
if [[ ${MUON_OVERLAP_GRAD_REDUCE:-0} == 1 ]]; then
    tuned_args+=(
        # Text-only DAPO batches skip the visual encoder and its projection in backward.
        '++actor_rollout_ref.actor.megatron.override_transformer_config.freeze_vision_model=true'
        '++actor_rollout_ref.actor.megatron.override_transformer_config.freeze_vision_projection=true'
        '++actor_rollout_ref.actor.megatron.override_ddp_config.overlap_grad_reduce=true'
        "++actor_rollout_ref.actor.megatron.override_ddp_config.bucket_size=${MUON_GRAD_BUCKET_SIZE:-268435456}"
    )
fi
if [[ -n ${VLLM_TUNED_CONFIG_FOLDER:-} ]]; then
    [[ -d "$VLLM_TUNED_CONFIG_FOLDER" ]] || { echo "Missing MoE config directory: $VLLM_TUNED_CONFIG_FOLDER" >&2; exit 1; }
    tuned_args+=("++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_TUNED_CONFIG_FOLDER='${VLLM_TUNED_CONFIG_FOLDER}'")
fi

if [[ ${1:-} == --check ]]; then
    args+=(--check)
    shift
else
    nsys --version
fi

args+=("actor_rollout_ref.actor.optim.muon_extra_scale_factor=${MUON_EXTRA_SCALE_FACTOR}")
exec bash "$VERL_DIR/scripts/hope/math/qwen35/run_math_qwen35.sh" "${args[@]}" \
    "actor_rollout_ref.rollout.enable_prefix_caching=${ROLLOUT_PREFIX_CACHING:-false}" \
    "++actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=${ROLLOUT_DISABLE_CUSTOM_ALL_REDUCE:-false}" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_VLLM_OUTPUT_BUDGET_MS='${VERL_VLLM_OUTPUT_BUDGET_MS:-5}'" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_SYNC_TRACE='${VERL_SYNC_TRACE:-1}'" \
    "${tuned_args[@]}" \
    "++ray_kwargs.ray_init.runtime_env.env_vars.VERL_DEEPEP_FUSED_MULTIHOT='${VERL_DEEPEP_FUSED_MULTIHOT:-1}'" \
    "+trainer.v1.actor_nsys_step=${ACTOR_NSYS_STEP:-5}" \
    "+trainer.v1.actor_nsys_local=${ACTOR_NSYS_LOCAL:-0}" \
    "+trainer.v1.r3_nsys_ranks=${ACTOR_NSYS_RANKS:-[0,2,8,10]}" "$@"
