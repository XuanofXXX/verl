#!/usr/bin/env bash
# Shared filtered-DAPO GMPO setup; wrappers select the routing correction.
# DRY_RUN=1 bash <wrapper>.sh prints settings without launching training.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
HOPE_DIR="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
VERL_ROOT="$(cd -- "${HOPE_DIR}/../.." && pwd)"

export POLICY_LOSS_MODE=geo_mean
export CLIP_RATIO_LOW=0.4
export CLIP_RATIO_HIGH=0.4
export ROUTING_REPLAY_MODE=disabled
export ENABLE_ROLLOUT_ROUTING_REPLAY=true
export ENABLE_ROUTING_DRIFT_METRIC=true
export ENABLE_REGRET_IS=false
export ENABLE_REPLAY_TOKEN_DROPOUT=false
export ENABLE_POLICY_ROUTER_DRIFT=false
export BYPASS_MODE=false

export TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-${VERL_ROOT}/data/dapo_filter/dapo-17k_filtered_no8of8.parquet}"
export TEST_DATA_PATH="${TEST_DATA_PATH:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/math_datasets/merged_test_dataset.parquet}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-2048}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-10240}"
export ACTOR_PP=2
export ACTOR_TP=1
export ACTOR_VPP=1
export RSPO_GAMMA_MIN="${ROUTING_REWEIGHT_GAMMA_MIN:-0.8}"
export ROUTING_REWEIGHT_GAMMA_MIN="${RSPO_GAMMA_MIN}"
export ROUTING_REWEIGHT_SYSTEM_ALPHA="${ROUTING_REWEIGHT_SYSTEM_ALPHA:-1.0}"
export ROUTING_REWEIGHT_POLICY_BETA=1.0
export ROUTING_REWEIGHT_POLICY_ANCHOR=megatron_old
# Each wrapper sets the actual switches and experiment name directly.
: "${ENABLE_RSPO:?Set ENABLE_RSPO in the experiment script}"
: "${ROUTING_REWEIGHT_ENABLED:?Set ROUTING_REWEIGHT_ENABLED in the experiment script}"
: "${ROUTING_REWEIGHT_MODE:?Set ROUTING_REWEIGHT_MODE in the experiment script}"
export RUN_PREFIX="${RUN_PREFIX:?Set RUN_PREFIX in the experiment script}_a${ROUTING_REWEIGHT_SYSTEM_ALPHA}_g${ROUTING_REWEIGHT_GAMMA_MIN}"

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    for key in RUN_PREFIX POLICY_LOSS_MODE CLIP_RATIO_LOW CLIP_RATIO_HIGH TRAIN_DATA_PATH TEST_DATA_PATH \
        MAX_PROMPT_LENGTH MAX_RESPONSE_LENGTH ACTOR_PP ACTOR_TP ACTOR_VPP ROUTING_REPLAY_MODE \
        ENABLE_ROLLOUT_ROUTING_REPLAY ENABLE_ROUTING_DRIFT_METRIC ENABLE_RSPO RSPO_GAMMA_MIN \
        ROUTING_REWEIGHT_ENABLED ROUTING_REWEIGHT_MODE ROUTING_REWEIGHT_SYSTEM_ALPHA \
        ROUTING_REWEIGHT_POLICY_BETA ROUTING_REWEIGHT_POLICY_ANCHOR ROUTING_REWEIGHT_GAMMA_MIN; do
        printf '%s=%s\n' "$key" "${!key}"
    done
    exit 0
fi
cd "$HOPE_DIR"
exec bash qwen3_30a3b_template.sh
