#!/usr/bin/env bash
# Fair routing comparison: same GMPO/data/parallelism; variant=policy.
set -euo pipefail
COMPARISON_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/routing_regret/202610"
export ENABLE_RSPO=false
export ROUTING_REWEIGHT_ENABLED=true
export ROUTING_REWEIGHT_MODE=policy
export RUN_PREFIX="oct26_filtered_gmpo_policy"
export WANDB_TAGS="routing_compare_202610,policy"
exec bash "${COMPARISON_DIR}/compare_common.bash"
