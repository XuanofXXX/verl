#!/usr/bin/env bash
# From scripts/hope: ./run_afo math/qwen35/parallel_test/actor_bench.sh 2
# Each layout is TP:EP:CP. "script" uses the selected experiment's own settings.
# BENCH_EXPERIMENT accepts a repo-relative path or a filename in parallel_test.
# BENCH_BASE_CONFIG replays a previously resolved training YAML.
# ACTOR_RECOMPUTE_MODES accepts script (inherit), blockN (first N of 40 layers) and none.
# A named experiment defaults to a single case. ACTOR_LAYOUTS / ACTOR_OFFLOAD_MODES can expand it.
set -euo pipefail

if [[ ${1:-} == --worker ]]; then
    shift
    # Keep compiled kernels across successive torchrun cases on this allocation.
    # Each local rank owns its cache, including the subprocesses used by its compiler.
    cache="${BENCH_NODE_CACHE:?}/${LOCAL_RANK:?}"
    export VERL_SKIP_RUNTIME_CACHE_ISOLATION=1
    export XDG_CACHE_HOME="${cache}/xdg" TRITON_CACHE_DIR="${cache}/triton"
    export TORCHINDUCTOR_CACHE_DIR="${cache}/inductor" TORCH_EXTENSIONS_DIR="${cache}/extensions"
    export CUDA_CACHE_PATH="${cache}/cuda" NUMBA_CACHE_DIR="${cache}/numba"
    export TILELANG_CACHE_DIR="${cache}/tilelang" TILELANG_TMP_DIR="${cache}/tilelang/tmp"
    export FLASHINFER_WORKSPACE_BASE="${cache}/flashinfer" VLLM_CACHE_ROOT="${cache}/vllm"
    mkdir -p "${XDG_CACHE_HOME}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}" \
        "${CUDA_CACHE_PATH}" "${NUMBA_CACHE_DIR}" "${TILELANG_TMP_DIR}" "${FLASHINFER_WORKSPACE_BASE}" "${VLLM_CACHE_ROOT}"
    exec python -m scripts.benchmark_qwen35_actor "$@"
fi

export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
cd "${VERL_DIR}"
export PATH="${VERL_DIR}/.venv/bin:${PATH}" PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUDA_DEVICE_MAX_CONNECTIONS=1
export TORCH_NCCL_AVOID_RECORD_STREAMS=1 NCCL_CUMEM_HOST_ENABLE=0
export LD_LIBRARY_PATH="/usr/local/conda/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
for lib in "${VERL_DIR}"/.venv/lib/python3.12/site-packages/nvidia/*/lib; do
    export LD_LIBRARY_PATH="${lib}:${LD_LIBRARY_PATH}"
done

experiment_dir=scripts/hope/math/qwen35/parallel_test
base_script=${BENCH_EXPERIMENT:-math_grpo_a2r1_tp2ep8cp4_no_offload.sh}
if [[ ${base_script} != */* ]]; then base_script="${experiment_dir}/${base_script}"; fi
default_layouts="script 2:8:2"
default_offloads="script optimizer cpu50 cpu100 param"
if [[ -n ${BENCH_EXPERIMENT:-} ]]; then default_layouts=script; default_offloads=script; fi
read -ra layouts <<< "${ACTOR_LAYOUTS:-${default_layouts}}"
# optimizer / param / param_optimizer move state between stages. cpuN runs N% of Adam on CPU.
read -ra offloads <<< "${ACTOR_OFFLOAD_MODES:-${default_offloads}}"
read -ra recompute_modes <<< "${ACTOR_RECOMPUTE_MODES:-script}"
source_run=1130_001842_qwen35_math_grpo_separate_async_seqs384_50steps_qwen35_35b_a3b_grpo_piDrift_tp2cp8ep8_pl4rl16_ut0.8_g24_psx1cgh5xru4vuomj
rollouts=${BENCH_ROLLOUT_JSONL:-"${VERL_DIR}/output/${source_run}/rollout_data/1.jsonl"}
check=false
if [[ ${1:-} == --check ]]; then check=true; shift; fi
if (( $# )); then echo 'Usage: bash actor_bench.sh [--check]' >&2; exit 2; fi

if [[ ${check} == true ]]; then
    work_dir=$(mktemp -d)
    trap 'rm -rf "${work_dir}"' EXIT
    node_rank=0
else
    # AFO supplies one host:port per worker. torchrun uses the head's assigned port.
    cluster=$(python -c 'import json, os; s=json.loads(os.environ["AFO_ENV_CLUSTER_SPEC"]); print(s["index"], len(s["worker"]), s["worker"][0])')
    read -r node_rank nodes endpoint <<< "${cluster}"
    work_dir="${VERL_OUTPUT_DIR:-${VERL_DIR}/output}/benchmarks/actor/qwen35_actor_bench_${AFO_APPID:?}"
    mkdir -p "${work_dir}"
    exec > >(tee "${work_dir}/log_rank${node_rank}.log") 2>&1
    BENCH_NODE_CACHE=$(mktemp -d "/tmp/actor-bench.${AFO_APPID}.XXXXXXXX")
    export BENCH_NODE_CACHE
    trap 'rm -rf "${BENCH_NODE_CACHE}"' EXIT
fi

config="${work_dir}/base_rank${node_rank}.yaml"
if [[ -n ${BENCH_BASE_CONFIG:-} ]]; then
    echo "Using saved Actor configuration ${BENCH_BASE_CONFIG}"
    cp -- "${BENCH_BASE_CONFIG}" "${config}"
else
    bash "${base_script}" --check > "${config}"
fi
topology=$(python - "${config}" <<'PY'
import sys
import yaml
with open(sys.argv[1]) as f:
    cfg = yaml.safe_load(f)
m = cfg["actor_rollout_ref"]["actor"]["megatron"]
print(f"{m['tensor_model_parallel_size']}:{m['expert_model_parallel_size']}:{m['context_parallel_size']}",
      cfg["trainer"]["nnodes"], cfg["trainer"]["n_gpus_per_node"])
PY
)
read -r script_layout actor_nodes gpus_per_node <<< "${topology}"
if [[ ${check} == false && ${nodes:-} != "${actor_nodes}" ]]; then
    echo "${base_script} requires ${actor_nodes} actor node(s), AFO allocated ${nodes}" >&2
    exit 2
fi
status=0
cases=()
for layout in "${layouts[@]}"; do
    if [[ ${layout} == script ]]; then layout=${script_layout}; fi
    bench=(--config "${config}" --experiment "${base_script}" --layout "${layout}" --rollouts "${rollouts}"
        --batch-size "${BENCH_BATCH_SIZE:-16}" --warmup "${BENCH_WARMUP:-1}" --steps "${BENCH_STEPS:-3}")
    for recompute in "${recompute_modes[@]}"; do
        if [[ ${check} == true ]]; then
            python -m scripts.benchmark_qwen35_actor "${bench[@]}" --recompute "${recompute}" --offload "${offloads[@]}" --check
            continue
        fi
        result_dir="${work_dir}"
        if [[ ${recompute} != script ]]; then result_dir="${work_dir}/recompute-${recompute}"; fi
        for mode in "${offloads[@]}"; do
            echo "Benchmarking ${base_script}  TP:EP:CP=${layout}  offload=${mode}  recompute=${recompute}"
            if python -m torch.distributed.run --nnodes="${nodes}" --nproc-per-node="${gpus_per_node}" --node-rank="${node_rank}" \
                --rdzv-id="${AFO_APPID}-${layout}-${mode}-${recompute}" --master-addr="${endpoint%:*}" --master-port="${endpoint##*:}" \
                --no-python bash "${VERL_DIR}/${experiment_dir}/actor_bench.sh" --worker "${bench[@]}" \
                --recompute "${recompute}" --offload "${mode}" --output-dir "${result_dir}"; then
                cases+=("ok/${recompute}/${mode}/${layout}")
            else
                echo "Actor benchmark failed for ${layout} ${mode} ${recompute} on node ${node_rank}" >&2
                cases+=("failed/${recompute}/${mode}/${layout}")
                status=1
            fi
        done
    done
done

if [[ ${check} == false && ${node_rank} == 0 ]]; then
    python - "${work_dir}" "${cases[@]}" <<'PY'
import json
import sys
from pathlib import Path

rows = []
for case in sys.argv[2:]:
    state, recompute, mode, layout = case.split("/")
    tp, ep, cp = layout.split(":")
    folder = Path(sys.argv[1])
    if recompute != "script":
        folder /= f"recompute-{recompute}"
    if mode != "script":
        folder /= mode
    if state == "failed":
        oom = any(folder.glob(f"tp{tp}_ep{ep}_cp{cp}.oom.rank*.json"))
        print(f"{layout} offload={mode} recompute={recompute}: {'CUDA_OOM' if oom else 'FAILED (see worker logs)'}")
        continue
    rows.append(json.loads((folder / f"tp{tp}_ep{ep}_cp{cp}.json").read_text()))
if len({row["batch_sha256"] for row in rows}) > 1:
    raise ValueError("Input batches differ across layouts")
print("TP:EP:CP  recompute  mode             param  opt_state  CPU_Adam%  old_log_prob_s  update_s  actor_s  actor_tok/s  peak_GiB  after_update_GiB  peak_reserved_GiB")
for row in sorted(rows, key=lambda r: r["update_s"]):
    layout = f"{row['tp']}:{row['ep']}:{row['cp']}"
    cpu_percent = 100 * row["optimizer_offload_fraction"] if row["optimizer_cpu_offload"] else 0
    print(f"{layout:8s}  {row['recompute_mode']:9s}  {row['offload_mode']:15s} {str(row['param_offload']):5s}  {str(row['optimizer_offload']):9s}"
          f" {cpu_percent:8.0f}  {row['old_log_prob_s']:14.2f} {row['update_s']:9.2f} {row['actor_s']:8.2f}"
          f" {row['actor_tokens_per_s']:12.0f} {row['peak_allocated_gib']:9.2f} {row['after_update_allocated_gib']:17.2f}"
          f" {row['peak_reserved_gib']:18.2f}")
PY
fi
exit "${status}"
