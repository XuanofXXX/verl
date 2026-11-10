#!/usr/bin/env bash
set -euo pipefail
HERE="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope/run_v1"
exec "$HERE/../../../.venv/bin/python" "$HERE/run.py" "$@"
