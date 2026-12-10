#!/usr/bin/env bash
# Two-node V1 pilot. No checkpoint, evaluation or W&B upload.
set -euo pipefail
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export TMAX_DATA_DIR=${TMAX_DATA_DIR:-$VERL_DIR/data/tmax_me2b/pool500}
export TMAX_RUN_PREFIX=tmax_pool500_smoke
export TMAX_ACTOR_NNODES=1 TMAX_ROLLOUT_NNODES=1 TMAX_TOTAL_TRAINING_STEPS=4
# Both ranks may proceed together. A concurrent local cadence probe holds this lock exclusively.
exec 8>"$TMAX_DATA_DIR/.pilot.lock"
flock -s 8
unset E2B_API_KEY SWANLAB_API_KEY
export WANDB_MODE=offline WANDB_PREFLIGHT=0
exec bash "$VERL_DIR/scripts/hope/terminal_bench/tmax_a2r2.sh" "$@" trainer.test_freq=-1 trainer.save_freq=-1
