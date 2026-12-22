#!/usr/bin/env bash
# Same math bypass setup, with REINFORCE and token-level truncated current / rollout weights.
set -euo pipefail

export ROLLOUT_CORR_LOSS_TYPE=reinforce
exec bash "$(dirname "${BASH_SOURCE[0]}")/math_grpo_a2r2_muon_64bs_bypass.sh" "$@"
