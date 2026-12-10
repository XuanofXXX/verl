
#!/usr/bin/env bash
# Submit with 3 workers. Reports go to <experiment>/nsys/actor_rank<R>_<PID>.nsys-rep.
set -euo pipefail

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export ACTOR_NNODES=2 ROLLOUT_NNODES=2
export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export RUN_PREFIX=math_grpo_muon_64bs
export ROUTING_REPLAY_MODE=R3

export DATA=math
export NUM_WARMUP_BATCHES=1
export ROLLOUT_MAX_NUM_SEQS=256
export SOFT_OVERLONG_PUNISHMENT=true
export FILTER_GROUPS_METRIC=reward
export FILTER_GROUPS_ENABLE=true
export MAX_RESPONSE_LENGTH=$((20 * 1024))

export PPO_MINI_BATCH_SIZE=16
export PARAMETER_SYNC_STEP=4
# Keep explicit shared budgets (including auto) and the existing log-prob budget.
export ACTOR_UPDATE_MAX_TOKEN_LEN_PER_GPU=12288
export LOGPROB_DECOMPOSITION_INTERVAL=1

# Both experiments measure route drift, including the non-replay baseline.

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
args+=("actor_rollout_ref.actor.optim.muon_extra_scale_factor=${MUON_EXTRA_SCALE_FACTOR}"
    "++trainer.v1.sampler.sampler_kwargs.math_curriculum.penalized_keep=${PENALIZED_KEEP:-0.5}"
    "++trainer.v1.sampler.sampler_kwargs.math_curriculum.wrong_keep=${WRONG_KEEP:-0.25}"
)
exec bash "$VERL_DIR/scripts/hope/qwen35/run_qwen35.sh" "${args[@]}" "$@"
