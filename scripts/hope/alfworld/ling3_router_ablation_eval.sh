#!/usr/bin/env bash
# Pure V1 validation of the four Ling3 router-swap cells; never starts training.
# On an allocated 2 x 8 GPU job:
#   bash scripts/hope/alfworld/ling3_router_ablation_eval.sh B75_R0
# CPU-only shape audit:
#   bash scripts/hope/alfworld/ling3_router_ablation_eval.sh B75_R0 --check
set -euo pipefail
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
variant=${1:?Expected B0_R0, B0_R75, B75_R0, or B75_R75}
shift
case "$variant" in
    B0_R0|B0_R75|B75_R0|B75_R75) ;;
    *) echo "Unknown ablation variant: $variant" >&2; exit 2 ;;
esac
export MODEL_PATH="${VERL_DIR}/output/router_analysis_20261116/models/${variant}"
test -f "${MODEL_PATH}/ablation_manifest.json"
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ ${1:-} == --check ]]; then
    exec "${VERL_DIR}/.venv/bin/python" -m verl.models.ling3.checkpoint --model "${MODEL_PATH}"
fi
if (( $# )); then
    echo "Only --check is accepted after the variant" >&2
    exit 2
fi
export VERL_CONFIG_PATH="${VERL_DIR}/verl/trainer/config"
export VERL_CONFIG_NAME=ppo_alfworld_trainer.yaml
export CUSTOM_REWARD_FUNCTION_PATH=""
export TRAIN_DATA_PATH="${VERL_DIR}/data/alfworld/train.parquet"
export TEST_DATA_PATH="${VERL_DIR}/data/alfworld/valid_seen.parquet,${VERL_DIR}/data/alfworld/valid_unseen.parquet"
export MODEL_NAME=ling3_tiny
export DIST_CKPT_PATH=""
export TRUST_REMOTE_CODE=True
export RUN_PREFIX="ling3_router_ablation_${variant}"
export TRACKING_LOGGERS='["console","tensorboard"]'
export WANDB_PREFLIGHT=0
export VERL_ISOLATE_TRITON_CACHE=1
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=false
export ENABLE_ROUTING_DRIFT_METRIC=false
export ENABLE_POLICY_ROUTER_DRIFT=false
export PARAMETER_METRICS_INTERVAL=0
export HIDDEN_STATE_METRICS_INTERVAL=0
export ADV_ESTIMATOR=grpo
export POLICY_LOSS_MODE=vanilla
export USE_KL_IN_REWARD=false
export USE_KL_LOSS=false
export KL_COEF=0
export KL_LOSS_COEF=0
export ENABLE_REGRET_IS=false
export ENABLE_RSPO=false
export BYPASS_MODE=false
export ENABLE_THINKING=false
export MAX_PROMPT_LENGTH=4096
export MAX_RESPONSE_LENGTH=16384
export TRAIN_BATCH_SIZE=32
export PPO_MINI_BATCH_SIZE=8
export ROLLOUT_N=16
export FILTER_GROUPS_ENABLE=false
export ROLLOUT_GPU_MEM_UTIL=0.8
export TOTAL_TRAINING_STEPS=1
export VAL_BEFORE_TRAIN=true
export TEST_FREQ=-1
export SAVE_FREQ=-1
export TRAINER_MODE=sync
export ACTOR_TP=1
export ACTOR_PP=2
export ACTOR_CP=8
export ACTOR_EP=8
export ACTOR_ETP=1
export ROLLOUT_TP=1
export ROLLOUT_DP=1
export ROLLOUT_EP=1
export PPO_MAX_TOKEN_LEN_PER_GPU=20480
unset E2B_API_KEY
cd "${VERL_DIR}/scripts/hope"
exec bash qwen3_30a3b_template.sh \
    trainer.use_v1=true \
    trainer.val_only=true \
    trainer.val_before_train=true \
    trainer.resume_mode=disable \
    'trainer.logger=[console,tensorboard]' \
    actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval=0 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.top_k=-1 \
    actor_rollout_ref.rollout.val_kwargs.n=2 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=true \
    data.validation_shuffle=false
