#!/usr/bin/env bash
# Submit with run_afo compare_backends.sh --queue llm --num-workers 2
set -euo pipefail

repo=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
cd "$repo"
source .venv/bin/activate
deps=${CHECKPOINT_BENCH_DEPS:-$repo/output/checkpoint_backend_bench_env/nixl1.5.2-mooncake0.3.14-kimi0.4.3rc0/site}
export PYTHONPATH="$deps:$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 RAY_USAGE_STATS_ENABLED=0 NCCL_CUMEM_HOST_ENABLE=0
export LD_LIBRARY_PATH="/usr/local/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
lib="$repo/.venv/lib/python3.12/site-packages/nvidia"
for component in cublas cudnn nccl nvjitlink cufft curand cusolver cusparse cusparselt cuda_runtime cuda_nvrtc cufile nvtx; do
    export LD_LIBRARY_PATH="$lib/$component/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done

driver=scripts/hope/checkpoint_bench/bench.py
if [[ ${1:-} == --check ]]; then
    python - <<'PY'
import torch
from checkpoint_engine.distributed.vllm_nccl import StatelessProcessGroup, create_stateless_process_group
from verl.checkpoint_engine import CheckpointEngineRegistry

group = create_stateless_process_group(StatelessProcessGroup, rank=0, world_size=1, store=torch.distributed.HashStore())
assert group.world_size == 1
print({n: CheckpointEngineRegistry.get(n).__name__ for n in ("nccl", "nixl", "mooncake", "kimi_ckpt_engine")})
PY
    exit
fi
read -r rank head port < <(python - <<'PY'
import json, os, socket
spec = json.loads(os.environ["AFO_ENV_CLUSTER_SPEC"])
assert len(spec["worker"]) == 2, spec["worker"]
host, _, port = spec["worker"][0].partition(":")
print(spec["index"], socket.gethostbyname(host), port or 6381)
PY
)
out="${VERL_OUTPUT_DIR:-$repo/output}/benchmarks/checkpoint/checkpoint_backend_bench_${AFO_APPID:?}"
mkdir -p "$out"
exec > >(tee -a "$out/node-$rank.log") 2>&1
echo "node=$rank host=$(hostname) output=$out"
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
export no_proxy="${no_proxy:-},${NO_PROXY:-},localhost,127.0.0.1,$head"
export NO_PROXY="$no_proxy"
export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
export NCCL_DEBUG_FILE="$out/nccl.%h.%p.log"
# Pick this container's IPv4 RoCE v2 GID rather than assuming the same index on every host.
if command -v show_gids >/dev/null; then
    gid=$(show_gids | awk '$1 ~ /^mlx5_/ && $5 ~ /^[0-9]+\./ && $6 == "v2" {if (!seen++) print $3}')
    if [[ -n "$gid" ]]; then
        export UCX_IB_GID_INDEX=${UCX_IB_GID_INDEX:-$gid}
        export MC_GID_INDEX=${MC_GID_INDEX:-$gid}
    fi
fi
export UCX_TLS=${UCX_TLS:-rc,sm,self,cuda}
export UCX_IB_ROCE_REACHABILITY_MODE=${UCX_IB_ROCE_REACHABILITY_MODE:-all}

wait_marker() {
    local path=$1 deadline=$((SECONDS + $2))
    until [[ -e "$path" ]]; do
        [[ ! -e "$out/head.exit" && $SECONDS -lt $deadline ]] || return 1
        sleep 2
    done
}

if [[ $rank == 0 ]]; then
    trap 'rc=$?; echo "$rc" > "$out/head.exit.tmp"; mv "$out/head.exit.tmp" "$out/head.exit"' EXIT
    ray start --head --node-ip-address="$head" --port="$port" --num-gpus=8 --disable-usage-stats
    touch "$out/head.ready"
    wait_marker "$out/worker.ready" 300
    python "$driver" --address "$head:$port" --output "$out/results.json"
else
    wait_marker "$out/head.ready" 300
    ray start --address="$head:$port" --num-gpus=8 --disable-usage-stats
    touch "$out/worker.ready"
    wait_marker "$out/head.exit" 7200
    exit "$(cat "$out/head.exit")"
fi
