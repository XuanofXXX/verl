#!/usr/bin/env bash
# Exercise the first distributed save with the full A2R1 training batch on 3 nodes.
set -euo pipefail
export ACTOR_NSYS_STEP=1 VERL_DEEPEP_FUSED_MULTIHOT=${VERL_DEEPEP_FUSED_MULTIHOT:-0}
export TOTAL_TRAINING_STEPS=1 SAVE_FREQ=1 TEST_FREQ=-1
exec bash "$(dirname "${BASH_SOURCE[0]}")/nsys_math_grpo_a2r1_R3_16k.sh" "$@"
