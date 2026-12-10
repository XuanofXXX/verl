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
export PRECOMPUTE_OLD_LOG_PROBS=true

args=()
# Opt in after inspecting the benchmark. Propagate the shared path to Ray workers.
tuned_args=()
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
