#!/usr/bin/env bash
set -euo pipefail
export LCB_POLICY=r3
here=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}/scripts/hope/qwen35
exec bash "$here/lcb_tools_eval.sh" "$@"
