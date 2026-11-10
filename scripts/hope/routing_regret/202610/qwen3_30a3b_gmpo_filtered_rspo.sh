#!/usr/bin/env bash
# Fair routing comparison: same GMPO/data/parallelism; variant=rspo.
set -euo pipefail
COMPARISON_DIR="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/routing_regret/202610"
export ENABLE_RSPO=true
export ROUTING_REWEIGHT_ENABLED=false
export ROUTING_REWEIGHT_MODE=none
export RUN_PREFIX="oct26_filtered_gmpo_rspo"
export WANDB_TAGS="routing_compare_202610,rspo"
exec bash "${COMPARISON_DIR}/compare_common.bash"
