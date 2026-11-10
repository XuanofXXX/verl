#!/usr/bin/env bash
# Run by remote_job.py in a worker-local session, independently of SSH.
set -eo pipefail
allocation=$1 run=$2 rank=$3 repo=$4 script=$5
shift 5
source "$allocation/state/worker-$rank.env"
if [[ -n "${RUN_V1_IDLE_SOCKET:-}" && "${RUN_V1_IDLE_HELD:-}" != 1 ]]; then
    exec "$RUN_V1_IDLE_PYTHON" "$allocation/gpu_idle.py" run --socket "$RUN_V1_IDLE_SOCKET" -- \
        bash "$0" "$allocation" "$run" "$rank" "$repo" "$script" "$@"
fi
workers=${WORKERS:-2}
cd "$repo"
# Match the training template before invoking Ray, including initial cleanup.
source "$repo/.venv/bin/activate"
command -v ray >/dev/null || { echo "Ray missing from $repo/.venv" >&2; exit 127; }
cleanup() {
    trap - EXIT INT TERM HUP
    touch "$run/stopped-$rank"
    ray stop -f || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
# run.py requires remote completion records before allowing another experiment.
ray stop -f
if [[ $rank == 0 ]]; then
    rm -f "${VERL_OUTPUT_DIR:-$repo/output}/stamp/.${AFO_APPID}.stamp"
fi
touch "$run/clean-$rank"
wait_file() {
    local file=$1 peer=$2
    for ((i=0; i<600; i++)); do
        [[ ! -e "$run/stopped-$peer" ]] || { echo "Peer stopped"; return 1; }
        [[ ! -e "$file" ]] || return 0
        sleep 1
    done
    echo "Timed out waiting for $file" >&2
    return 1
}
for ((peer=0; peer<workers; peer++)); do
    [[ $peer == "$rank" ]] || wait_file "$run/clean-$peer" "$peer"
done
if [[ $rank != 0 ]]; then
    # This template prints readiness after ray start and timestamp publication.
    for ((i=0; i<600; i++)); do
        [[ ! -e "$run/stopped-0" ]] || exit 1
        if grep -qx 'Ray head node started' "$run/head.log" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    [[ $i -lt 600 ]] || { echo 'Timed out waiting for Ray head'; exit 1; }
    # Stop the worker's tail -f when the head experiment exits.
    parent=$$
    (
        while [[ ! -e "$run/stopped-0" ]]; do sleep 2; done
        # Signal this foreground process group, including the experiment's tail.
        kill -TERM -- "-$(ps -o pgid= -p "$parent" | tr -d ' ')"
    ) &
    watcher=$!
    trap 'kill "$watcher" 2>/dev/null || true; cleanup' EXIT
    bash "$script" "$@"
else
    bash "$script" "$@" 2>&1 | tee "$run/head.log"
fi
