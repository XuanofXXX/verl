#!/usr/bin/env bash
# Two-node, validation-only replay of the December 15 Code checkpoints.
set -euo pipefail
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
case "${LCB_POLICY:-native}" in
    native) run=1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe ;;
    r3) run=1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801 ;;
    *) echo "Expected LCB_POLICY=native or r3" >&2; exit 2 ;;
esac
ckpt=${EVAL_CKPT:-${VERL_OUTPUT_DIR:-$VERL_DIR/output}/$run/checkpoint/global_step_300}
[[ -f "$ckpt/actor/model/dist_ckpt/.metadata" ]] || { echo "Missing actor at $ckpt" >&2; exit 2; }
export RUN_PREFIX="lcb_tools_${LCB_POLICY:-native}_${ckpt##*/}"
export DATA=code CODECONTESTS_MULTITURN=1 TRAINER_MODE=sync RESUME_MODE=resume_path
export VAL_BEFORE_TRAIN=true VAL_ROLLOUT_N=4 ENABLE_INITIAL_ROLLOUT_CACHE=false
export ACTOR_CP=4 PPO_MINI_BATCH_SIZE=8 PARAMETER_SYNC_STEP=2 MAX_RESPONSE_LENGTH=40960
export ROLLOUT_MAX_NUM_SEQS=256 PARAM_OFFLOAD=True OPTIMIZER_OFFLOAD=True
export ROUTING_REPLAY_MODE=disabled ENABLE_ROLLOUT_ROUTING_REPLAY=false
export ENABLE_ROUTING_DRIFT_METRIC=false LOGPROB_DECOMPOSITION_INTERVAL=0 FILTER_GROUPS_ENABLE=false
exec bash "$VERL_DIR/scripts/hope/qwen35/run_qwen35.sh" "$@" \
    trainer.val_only=true trainer.nnodes=2 trainer.del_local_ckpt_after_load=false \
    "trainer.resume_from_path=$ckpt" 'actor_rollout_ref.actor.checkpoint.load_contents=[model]' \
    data.custom_cls.path=pkg://examples.codecontests.livecodebench_tools \
    data.custom_cls.name=LiveCodeBenchToolDataset \
    "actor_rollout_ref.rollout.multi_turn.tool_config_path=$VERL_DIR/examples/codecontests/livecodebench_tools.yaml"
