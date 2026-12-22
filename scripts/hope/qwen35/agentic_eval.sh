#!/usr/bin/env bash
# Two-node V1 validation with the original 16-GPU actor layout and no training rollout pool.
set -euo pipefail
here=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}/scripts/hope/qwen35
export TRAINER_MODE=sync VAL_BEFORE_TRAIN=true VAL_ROLLOUT_N=2
export RUN_PREFIX=agentic_eval_base RESUME_MODE=disable
args=(trainer.val_only=true trainer.del_local_ckpt_after_load=false algorithm.filter_groups.enable=false)
if [[ -n ${EVAL_CKPT:-} ]]; then
    [[ $EVAL_CKPT =~ /global_step_([0-9]+)$ && -d "$EVAL_CKPT/actor/model/dist_ckpt" ]] || exit 2
    export RUN_PREFIX="agentic_eval_step${BASH_REMATCH[1]}" RESUME_MODE=resume_path
    args+=("trainer.resume_from_path=$EVAL_CKPT")
fi
exec bash "$here/agentic_grpo_a2r3_muon_64bs.sh" "$@" "${args[@]}"
