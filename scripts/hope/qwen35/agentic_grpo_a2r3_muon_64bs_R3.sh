#!/usr/bin/env bash
# Match the Agentic GRPO Muon baseline, replaying rollout routes for actor updates.
set -euo pipefail
export RUN_PREFIX=agentic_grpo_muon_R3
export AGENTIC_ROUTING_REPLAY_MODE=R3 ENABLE_ROLLOUT_ROUTING_REPLAY=true
exec bash "$(dirname "${BASH_SOURCE[0]}")/agentic_grpo_a2r3_muon_64bs.sh" "$@"
