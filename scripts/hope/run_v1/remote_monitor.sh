#!/usr/bin/env bash
# Read-only monitoring; do not acquire the experiment lease or stop idle GPU loads.
set -euo pipefail
allocation=$1 rank=$2 repo=$3
source "$allocation/state/worker-$rank.env"
source "$repo/.venv/bin/activate"
exec "$repo/.venv/bin/nvitop"
