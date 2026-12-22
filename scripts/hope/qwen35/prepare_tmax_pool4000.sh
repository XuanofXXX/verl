#!/usr/bin/env bash
# Prepare the Qwen3.5 agentic dataset on ME2B. Run once or repeat to resume.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="$PWD:$PWD/benchmark${PYTHONPATH:+:$PYTHONPATH}"
output=${TMAX_DATA_DIR:-data/tmax_me2b/pool4000}
candidates=()
if [[ -f "$output/candidates.json" ]]; then
    candidates=(--candidates-file "$output/candidates.json")
fi

# Each accepted task is built and verified here. Temporary templates are
# retired by the pool. ME2B may reuse their build layers during rollout.
exec .venv-harbor/bin/python -m harbor_me2b.prepare_training \
    --output "$output" "${candidates[@]}" \
    --count 4000 --valid-size 0 --terminal-bench --max-candidates 8000 \
    --pool-capacity 64 --workers 2 \
    --max-concurrent 50 --max-turns 100 \
    "$@"
