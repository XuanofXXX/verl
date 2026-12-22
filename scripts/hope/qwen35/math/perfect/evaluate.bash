#!/usr/bin/env bash
set -euo pipefail
repo=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
variant=$1
shift
export DATA=math TRAINER_MODE=sync ACTOR_CP=4 PARAMETER_SYNC_STEP=2
export ROUTING_REPLAY_MODE=disabled PARAM_OFFLOAD=True ROLLOUT_GPU_MEM_UTIL=0.65 ROLLOUT_MAX_NUM_SEQS=128
export ENABLE_INITIAL_ROLLOUT_CACHE=false FILTER_GROUPS_ENABLE=false
export TEST_DATA_PATH="$repo/data/dapo_math_perfect_20261205/eval.parquet"
export CUSTOM_REWARD_FUNCTION_PATH="$repo/scripts/hope/qwen35/math/perfect/score.py"
export VAL_BEFORE_TRAIN=true VAL_ROLLOUT_N=16 VALIDATION_PASS_AT_KS='[1,2,4,8,16]'
export RUN_PREFIX="math_perfect_infer_${variant}" RESUME_MODE=disable
args=(trainer.val_only=true trainer.del_local_ckpt_after_load=false data.max_response_length=16384
      actor_rollout_ref.actor.megatron.forward_only=true
      actor_rollout_ref.rollout.val_kwargs.temperature=1.0 actor_rollout_ref.rollout.val_kwargs.top_p=1.0
      actor_rollout_ref.rollout.val_kwargs.top_k=-1)
case "$variant" in
    grpo) id=psx1wg29xru396rfe ;;
    r3) id=psxb5orxrw45n801 ;;
    tis) id=psx25z6yxru396rfe ;;
    base) id= ;;
    *) exit 2 ;;
esac
if [[ -n $id ]]; then
    paths=("$repo"/output/*_math_*_"$id"/checkpoint/global_step_300)
    [[ ${#paths[@]} == 1 && -d ${paths[0]}/actor/model/dist_ckpt ]]
    # Initialize directly from the distributed model shards without restoring training state.
    args+=("actor_rollout_ref.actor.megatron.dist_checkpointing_path=${paths[0]}/actor/model/dist_ckpt")
fi
exec bash "$repo/scripts/hope/qwen35/run_qwen35.sh" "$@" "${args[@]}"
