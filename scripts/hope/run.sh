#!/bin/bash
set -euo pipefail

cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/scripts/hope

TEMPLATE="$(dirname "$(readlink -f "$0")")/template.hope"
if [[ ! -f "$TEMPLATE" ]]; then
    echo "Error: template not found: $TEMPLATE" >&2
    exit 1
fi

RAW="$1"
QUEUE=""
NUM_WORKERS="2"

# If $2 is a number, it's actually num_workers (queue is left default);
# otherwise $2 is the queue and $3 (if given) is num_workers.
if [[ "${2:-}" =~ ^[0-9]+$ ]]; then
    NUM_WORKERS="$2"
else
    QUEUE="${2:-}"
    NUM_WORKERS="${3:-2}"
fi

DEFAULT_QUEUE="root.zw05_training_cluster.hadoop-peisongpa.open_training"
if [[ "$QUEUE" == "llm" ]]; then
    QUEUE="root.zw05_training_cluster.hadoop-peisongpa.llm"
elif [[ "$QUEUE" == "yiyao" ]]; then
    QUEUE="root.zw05_training_cluster.hadoop-peisongpa.job_yiyao"
elif [[ -z "$QUEUE" ]]; then
    QUEUE="$DEFAULT_QUEUE"
fi

# usergroup follows the queue: job_yiyao uses hadoop-hmart-peisongpa,
# everything else uses hadoop-peisongpa-llm-dolphin.
# BASE_DIR follows the same split so the worker script can resolve paths
# inside the container regardless of which group owns the files.
if [[ "$QUEUE" == "root.zw05_training_cluster.hadoop-peisongpa.job_yiyao" ]]; then
    USERGROUP="hadoop-hmart-peisongpa"
    OUTPUT_DIR=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/xiachunxuan/verl/output
else
    USERGROUP="hadoop-peisongpa-llm-dolphin"
    OUTPUT_DIR=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/output
fi

# Accept a path or a bare name in the current directory; .sh extension is optional
if [[ "$RAW" != *.sh && ! -e "$RAW" ]]; then
    RAW="${RAW}.sh"
fi

INPUT="$(realpath -e "$RAW")" || { echo "Error: script not found: $1" >&2; exit 1; }

SCRIPT_DIR="$(dirname "$INPUT")"
SCRIPT_NAME="$(basename "$INPUT")"
HOPE_NAME="${SCRIPT_NAME%.sh}.hope"

HOPE_PATH="${SCRIPT_DIR}/${HOPE_NAME}"
# trap 'rm -f "$HOPE_PATH"' EXIT
sed "s#\${SCRIPT}#${SCRIPT_NAME}#g; s#\${QUEUE}#${QUEUE}#g; s#\${USERGROUP}#${USERGROUP}#g; s#\${OUTPUT_DIR}#${OUTPUT_DIR}#g; s#\${NUM_WORKERS}#${NUM_WORKERS}#g" "$TEMPLATE" > "$HOPE_PATH"
echo "Generated $HOPE_PATH"


cd "$SCRIPT_DIR"

cat "$HOPE_PATH"

sleep 5
exec hope run "$HOPE_PATH" --creator=xiachunxuan
