#!/usr/bin/env bash
# GRPO | text | Megatron training | NVIDIA GPUs
# Shared MoE training template. Override MODEL_NAME / MODEL_PATH for other models.
# Forward experiment-specific Hydra overrides without shell word splitting.
TRAINER_MODE=${TRAINER_MODE:-sync}
config_check=false
if [[ ${1:-} == --check ]]; then
    config_check=true
    shift
    exec {config_stdout}>&1
    exec 1>&2
fi
EXPERIMENT_OVERRIDES=("$@")
export TZ='Asia/Shanghai'
time_stamp=$(date +"%m%d_%H%M%S")
SCRIPT_PATH="$(realpath "${BASH_SOURCE[0]}")"

# Archive a short communication baseline before launching the trainer. Diagnostics
# run in a separate process and use a per-experiment file store, leaving Ray's port free.
run_comm_preflight() (
    set +x
    local base="$LOG_DIR/comm_preflight" out rc=0
    mkdir -p "$base" || return 1
    out=$(mktemp -d "$base/worker-${node_rank}-XXXXXXXX") || return 1
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET,ENV NCCL_DEBUG_FILE="$out/nccl.%h.%p.log" \
        timeout -k 5s 60s "$VERL_DIR/.venv/bin/python" -u - "$out" > "$out/worker.log" 2>&1 <<'PY_COMM' || rc=$?
import json
import os
import socket
import subprocess
import sys
from datetime import timedelta
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter_ns


def ping_pong(dist, torch, device, src, dst, rank, size):
    buf = torch.full((size,), rank % 256, dtype=torch.uint8, device=device)
    reply = torch.empty_like(buf)
    samples = []
    for i in range(11):
        if rank == src:
            start = perf_counter_ns()
            dist.send(buf, dst)
            dist.recv(reply, dst)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if i >= 2:
                samples.append((perf_counter_ns() - start) / 1000)
        else:
            dist.recv(reply, src)
            dist.send(reply, src)
    if reply[0].item() != src % 256:
        raise RuntimeError(f"unexpected reply from pair {src},{dst}")
    return samples


def measure_pairs(dist, torch, device, rank, workers, out):
    for src, dst in combinations(range(len(workers)), 2):
        # Serialize pairs to avoid measuring contention from another benchmark pair.
        for size in (8, 1024 * 1024):
            if rank in (src, dst):
                samples = ping_pong(dist, torch, device, src, dst, rank, size)
                if rank == src:
                    result = {
                        "src": workers[src],
                        "dst": workers[dst],
                        "src_rank": src,
                        "dst_rank": dst,
                        "bytes_each_way": size,
                        "rtt_us": samples,
                        "median_rtt_us": median(samples),
                        "max_rtt_us": max(samples),
                    }
                    with (out / "pairs.jsonl").open("a") as file:
                        print(json.dumps(result), file=file)
        dist.barrier()


def main():
    spec = json.loads(os.environ["AFO_ENV_CLUSTER_SPEC"]) if os.getenv("AFO_ENV_CLUSTER_SPEC") else {"worker": [socket.gethostname()], "index": 0}
    workers = spec["worker"]
    rank = int(spec["index"])
    out = Path(sys.argv[1])
    metadata = {
        "worker_rank": rank,
        "endpoint": workers[rank],
        "pod": socket.gethostname(),
        "physical_node": os.getenv("K8S_NODE_NAME"),
        "workers": workers,
    }
    node_file = out / "node.json"
    node_file.write_text(json.dumps(metadata) + "\n")
    for cmd in (["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name,driver_version", "--format=csv"], ["nvidia-smi", "topo", "-m"]):
        try:
            subprocess.run(cmd, timeout=5, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            print(exc)
    for port in sorted(Path("/sys/class/infiniband").glob("*/ports/*")):
        for key in ("state", "rate", "link_layer"):
            try:
                print(port / key, (port / key).read_text().strip())
            except OSError as exc:
                print(exc)
    if len(workers) == 1:
        print("single worker: topology recorded, no inter-node peer")
        return

    import torch
    import torch.distributed as dist

    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    metadata.update(gpu=props.name, uuid=str(props.uuid), torch=str(torch.__version__), nccl=torch.cuda.nccl.version())
    node_file.write_text(json.dumps(metadata) + "\n")
    dist.init_process_group(
        "nccl",
        init_method=(out.parent / "rendezvous").resolve().as_uri(),
        rank=rank,
        world_size=len(workers),
        timeout=timedelta(seconds=25),
        device_id=device,
    )
    dist.barrier()
    measure_pairs(dist, torch, device, rank, workers, out)
    dist.destroy_process_group()


main()
PY_COMM
    echo "exit_code=$rc finished=$(date -Is)" >> "$out/worker.log"
    echo "[comm_preflight] exit_code=$rc output=$out"
)

###################################### Experiment tracking ######################################
# Always keep WandB logs (offline by default); optionally also enable SwanLab.
# WANDB_MODE and SWANLAB_MODE are independent, so offline WandB can coexist with cloud SwanLab.
# Read API keys from the launch environment before enabling xtrace.
# export SWANLAB_API_KEY='oa565t5popChwlnWJYi7h'
# Keep an SDK login on the CodeLab machine from redirecting cloud credentials.
export WANDB_BASE_URL="${WANDB_BASE_URL:-https://api.wandb.ai}"
verl_root=${VERL_DIR:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl"}
wandb_config_dir="$verl_root/../../wandb_local"
if [[ -z ${WANDB_API_KEY:-} && ${WANDB_BASE_URL%/} == https://api.wandb.ai && -r "$wandb_config_dir/cloud.key" ]]; then
    IFS= read -r WANDB_API_KEY < "$wandb_config_dir/cloud.key"
    export WANDB_API_KEY
fi
TRACKING_BACKENDS=(console tensorboard wandb)
wandb_live_sync=0
if [[ ${WANDB_CHECK_ONLY:-0} != 1 && -z ${WANDB_RESUME:-} ]]; then
    # By default the trainer writes locally and rank 0 owns the uploader.
    # Keep an explicitly requested SDK mode, including fully offline jobs.
    if [[ -z ${WANDB_MODE:-} ]]; then
        wandb_live_sync=${VERL_WANDB_LIVE_SYNC:-1}
    elif [[ $WANDB_MODE == offline ]]; then
        wandb_live_sync=${VERL_WANDB_LIVE_SYNC:-0}
    fi
    export WANDB_MODE="${WANDB_MODE:-offline}"
fi
if [[ -n "${SWANLAB_API_KEY:-}" ]]; then
    TRACKING_BACKENDS+=(swanlab)
    export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
fi
# Hydra accepts an unquoted list of backend names.
TRACKING_LOGGERS="[$(IFS=,; echo "${TRACKING_BACKENDS[*]}")]"
export NLTK_DATA="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/data/IFBench/nltk_data"

set -euo pipefail
###################################### Env prepare ######################################
# env_path='/usr'
# export PATH="${env_path}/bin:$PATH"
# export CUDA_HOME=/usr/local/cuda
# export LD_LIBRARY_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}
# export CUDNN_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn
# export CPLUS_INCLUDE_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn/include

# export CUDA_HOME=/usr/local/cuda
# export PATH=$CUDA_HOME/bin:$PATH
# export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
# export LD_LIBRARY_PATH=/opt/mtos/gcc-toolset-12/root/usr/lib64:$LD_LIBRARY_PATH
# export LIBRARY_PATH=$CUDA_HOME/lib64:$LIBRARY_PATH
# export CPATH=$CUDA_HOME/include:$CPATH
# source /opt/rh/devtoolset-8/enable
# export LD_LIBRARY_PATH=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/zhangwei/envs/py310_verl_cu122/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
# cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/project/verl

# export NVTE_DEBUG=1 
# export NVTE_DEBUG_LEVEL=2
export LD_LIBRARY_PATH=/usr/local/conda/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONPATH=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl${PYTHONPATH:+:$PYTHONPATH}
VENV=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/.venv/lib/python3.12/site-packages
export LD_LIBRARY_PATH=$VENV/nvidia/cublas/lib:$VENV/nvidia/cudnn/lib:$VENV/nvidia/nccl/lib:$VENV/nvidia/nvjitlink/lib:$VENV/nvidia/cufft/lib:$VENV/nvidia/curand/lib:$VENV/nvidia/cusolver/lib:$VENV/nvidia/cusparse/lib:$VENV/nvidia/cusparselt/lib:$VENV/nvidia/cuda_runtime/lib:$VENV/nvidia/cuda_nvrtc/lib:$VENV/nvidia/cufile/lib:$VENV/nvidia/nvtx/lib:$LD_LIBRARY_PATH

if [ -n "${DEBUG:-}" ]; then
    export NCCL_DEBUG=INFO
    export NCCL_DEBUG_SUBSYS=INIT,BOOTSTRAP,ENV,NET
    export RAY_DEDUP_LOGS=0
fi

export NCCL_CUMEM_HOST_ENABLE=0

###################################### SingleNode or MultiNodes ######################################
# 获取eth0的IP地址
# node_ip=$(ip addr show eth0 | grep -oP '(?<=inet\s)\d+(\.\d+){3}')
# echo "node_ip (eth0): $node_ip"
node_ip="localhost"
# 获取主节点的IP地址（从eth0接口）
# 若 AFO_ENV_CLUSTER_SPEC 存在且非空，则多机环境；否则单机环境
if [ -n "${AFO_ENV_CLUSTER_SPEC:-}" ]; then
    # 多机环境：从集群信息中获取主节点地址与节点序号
    master_addr=$(echo $AFO_ENV_CLUSTER_SPEC | python3 -c "import sys, json; print(json.load(sys.stdin)['worker'][0])")
    node_rank=$(echo $AFO_ENV_CLUSTER_SPEC | python3 -c "import sys, json; print(json.load(sys.stdin)['index'])")
    NNODES=$(echo $AFO_ENV_CLUSTER_SPEC | python3 -c "import sys, json; print(len(json.load(sys.stdin)['worker']))")
    echo $AFO_ENV_CLUSTER_SPEC | python3 -m json.tool
else
    # 单机环境：使用本机地址作为主节点
    master_addr="${node_ip}:6381"
    node_rank=0
    NNODES=1
fi

echo "master_addr: $master_addr"
echo "node_rank: $node_rank"
echo "NNODES: $NNODES"
echo "$(df -h)"
echo "$(df -i /dev/shm)"
echo "$(mount | grep -F '/dev/shm')"
echo "$(ls -ld /dev/shm)"
head_hostname=$(echo $master_addr | cut -d':' -f1)
port=$(echo $master_addr | cut -d':' -f2)
[ -z "$port" ] && port=6381
local_address="127.0.0.1:${port}"
echo "local_address: $local_address"

# 单机/多机标志：单机(NNODES==1)直接 python 启动，让 main_ppo 自己 ray.init() 本地集群；
# 多机(NNODES>1)才手动 ray start + ray job submit。
MULTI_NODE=0; [ "$NNODES" -gt 1 ] && MULTI_NODE=1
echo "MULTI_NODE: $MULTI_NODE"
export CUDA_DEVICE_MAX_CONNECTIONS=${CUDA_DEVICE_MAX_CONNECTIONS:-1}   # For megatron communication/computation overlapping

export http_proxy=http://10.217.142.63:8080
export HTTP_PROXY=http://10.217.142.63:8080
export https_proxy=http://10.217.142.63:8080
export HTTPS_PROXY=http://10.217.142.63:8080
export no_proxy="${no_proxy:+${no_proxy},}${NO_PROXY:+${NO_PROXY},}127.0.0.1,localhost,::1,${head_hostname:-localhost}"
export NO_PROXY="$no_proxy"

# /dev/shm 过小会导致 NCCL 创建共享内存段时报 "No space left on device"，使 vLLM 多 worker hang 在 all_gather。看可用空间（残留 cuda.shm 文件会吃掉可用量），不足 2GB 就禁用 NCCL SHM 走 P2P/socket 兜底。
# SHM_AVAIL_KB=$(df -P /dev/shm | awk 'NR==2{print $4}')
# SHM_LIMIT_KB=$((2 * 1024 * 1024))   # 2GB in KB
# if [ -n "$SHM_AVAIL_KB" ] && [ "$SHM_AVAIL_KB" -lt "$SHM_LIMIT_KB" ]; then
#     export NCCL_SHM_DISABLE=1
#     echo "WARNING: /dev/shm available ${SHM_AVAIL_KB}KB < ${SHM_LIMIT_KB}KB, set NCCL_SHM_DISABLE=1"
# fi

# ----- Ray / runtime env (shared by single- and multi-node) -----
###################################### Env For Train ######################################

export RAY_ENABLE_REDIS=0
export RAY_DISABLE_LEGACY_REDIS=1
export NUMEXPR_MAX_THREADS=48
export HYDRA_FULL_ERROR=1
export VLLM_MSGPACK_ZERO_COPY_THRESHOLD=999999999
# export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$verl_root"
source .venv/bin/activate

# W&B preflight runs before any Ray cleanup, model loading or GPU work.
# It creates a dedicated online run and syncs one metric through the SDK.
# WANDB_CHECK_ONLY=1 bash scripts/hope/qwen3_30a3b_template.sh checks and exits.
# WANDB_PREFLIGHT=0 skips the automatic check; CHECK_ONLY always runs it.
# WANDB_CHECK_MAX_ATTEMPTS=20, WANDB_CHECK_RETRY_DELAY=3 and
# WANDB_CHECK_TIMEOUT=120 bound attempts, initial backoff and each child process.
# Preflight backoff grows by 1.5, capped at 30s (or the initial delay if larger).
# Training W&B work runs in a background thread with ordered, nonblocking retries.
# VERL_WANDB_MAX_ATTEMPTS=10 / VERL_WANDB_RETRY_DELAY=2 (initial delay),
# VERL_WANDB_RETRY_MAX_DELAY=30; delay grows by 1.5 each retry.
run_wandb_check() {
    if [[ "${node_rank}" != "0" ]] || [[ "${WANDB_PREFLIGHT:-1}" != "1" && "${WANDB_CHECK_ONLY:-0}" != "1" ]]; then
        return 0
    fi
    local wandb_check_dir="${WANDB_CHECK_DIR:-${LOG_DIR:-${VERL_OUTPUT_DIR:-${PWD}/output}/wandb_check_${time_stamp}_${AFO_APPID:-local}}/wandb_preflight}"
    mkdir -p "${wandb_check_dir}"
    python3 -u -m scripts.hope.check_wandb \
        --project "${PROJECT_NAME:-${WANDB_PROJECT:-MoE_RL}}" \
        --max-attempts "${WANDB_CHECK_MAX_ATTEMPTS:-20}" \
        --retry-delay "${WANDB_CHECK_RETRY_DELAY:-3}" \
        --attempt-timeout "${WANDB_CHECK_TIMEOUT:-120}" \
        --output-dir "${wandb_check_dir}" 2>&1 | tee "${wandb_check_dir}/connectivity.log"
}
if [[ "${WANDB_CHECK_ONLY:-0}" == "1" && "${config_check:-false}" == false ]]; then
    run_wandb_check
    echo "W&B check-only mode finished; training was not started."
    exit 0
fi


########################### Data ###########################

TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/data/gsm8k/train.parquet"}
# Use ``-`` rather than ``:-`` here: experiments intentionally set this to an
# empty string to disable validation. With ``:-``, that empty value is treated
# as unset and silently re-enables the GSM8K validation file. A custom IFEval
# reward is then called on an ``openai/gsm8k`` batch.
TEST_DATA_PATH=${TEST_DATA_PATH-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/data/gsm8k/test.parquet"}
# TEST_DATA_PATH 支持逗号、空格和 Parquet 路径之间的加号。
# 输出 OmegaConf 列表，verl 按 data_source 分别报告指标。
_val_items=""
for _p in $(printf '%s' "${TEST_DATA_PATH//.parquet+/.parquet,}" | tr ',' ' '); do
    [ -z "${_p}" ] && continue
    _val_items+="'${_p}',"
done
_val_items="${_val_items%,}"
VAL_FILES="[${_val_items}]"

# The v1 trainer always constructs a validation dataloader.  An empty
# ``data.val_files`` is fine only when validation itself is disabled: otherwise
# its validation loop reaches TransferQueue with an empty key list.
if [ -n "${_val_items}" ]; then
    validation_enabled=true
    val_before_train=${VAL_BEFORE_TRAIN:-false}
    test_freq=${TEST_FREQ:-15}
else
    validation_enabled=false
    val_before_train=false
    test_freq=-1
fi
echo "validation_enabled=${validation_enabled}; VAL_FILES=${VAL_FILES}; val_before_train=${val_before_train}; test_freq=${test_freq}"
SAVE_FREQ=${SAVE_FREQ:-15}

# TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/verl_megatron_fullyAsync/data_unify/rl_think_train_12k.parquet"}
# TEST_DATA_PATH=${TEST_DATA_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/verl_megatron_fullyAsync/data_unify/rl_think_test_1k.parquet"}
# export CUSTOM_REWARD_FUNCTION_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/chenxinzhu/verl_megatron_fullyAsync/training/reward_func.py"

# Thinking 模式开关（True/False）。非空时同时下发：
#   data.enable_thinking                       -> rl_dataset 超长 prompt 过滤时的长度计算
#   +data.apply_chat_template_kwargs.enable_thinking -> AgentLoop 渲染 rollout prompt（真正生效）
# 留空 = 两个都不传，走模型 chat template 自身默认。
ENABLE_THINKING=${ENABLE_THINKING-}

custom_reward_function_path=${CUSTOM_REWARD_FUNCTION_PATH:-}

########################### Train data config ###########################

train_batch_size=${TRAIN_BATCH_SIZE:-256}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-64}
rollout_n=${ROLLOUT_N:-8} #降低rollout num 16->8

ppo_micro_batch_size_per_gpu=${PPO_MICRO_BATCH_SIZE_PER_GPU:-1} #2->1
log_prob_micro_batch_size_per_gpu=${LOG_PROB_MICRO_BATCH_SIZE_PER_GPU:-1} #4->2->1

max_prompt_length=${MAX_PROMPT_LENGTH:-$((1024 * 2))}
max_response_length=${MAX_RESPONSE_LENGTH:-$((1024 * 4))}
ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU:-$(((max_prompt_length + max_response_length) * ppo_micro_batch_size_per_gpu))}
log_prob_max_token_len_per_gpu=${LOG_PROB_MAX_TOKEN_LEN_PER_GPU:-$ppo_max_token_len_per_gpu}

########################### Parallel config ###########################

actor_lr=${ACTOR_LR:-1e-6}
lr_warmup_steps_ratio=${LR_WARMUP_STEPS_RATIO:-0.1}
actor_pp=${ACTOR_PP:-1}
actor_vpp=${ACTOR_VPP:-1}
actor_tp=${ACTOR_TP:-1}
actor_cp=${ACTOR_CP:-8}
actor_ep=${ACTOR_EP:-8}
actor_etp=${ACTOR_ETP:-1}
rollout_tp=${ROLLOUT_TP:-2}
rollout_ep=${ROLLOUT_EP:-8}
rollout_dp=${ROLLOUT_DP:-4} # 约束: expert_parallel_size == tensor_model_parallel_size * data_parallel_size
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.5}

# offload=${OFFLOAD:-True}
PARAM_OFFLOAD=${PARAM_OFFLOAD:-True}
REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-True}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-True}
# Run distributed Adam updates on CPU for the selected fraction of parameters.
OPTIMIZER_CPU_OFFLOAD=${OPTIMIZER_CPU_OFFLOAD:-False}
OPTIMIZER_OFFLOAD_FRACTION=${OPTIMIZER_OFFLOAD_FRACTION:-1.0}

# Run by steps if TOTAL_TRAINING_STEPS is set; otherwise by TOTAL_TRAINING_EPOCHS
# (1 epoch = len(train_dataset) // train_batch_size steps).
total_training_steps=${TOTAL_TRAINING_STEPS:-}
total_training_epochs=${TOTAL_TRAINING_EPOCHS:-}

########################### derived defaults ###########################
actor_use_dynamic_bsz=True
rollout_log_prob_use_dynamic_bsz=True
ref_log_prob_use_dynamic_bsz=True
trainer_balance_batch=True
ROUTING_REPLAY_MODE=${ROUTING_REPLAY_MODE:-R3}        # R2 | R2.5 | R3
ROUTING_REPLAY_MARGIN=${ROUTING_REPLAY_MARGIN:-0.1}
ROUTING_REPLAY_LOCK_OLD=${ROUTING_REPLAY_LOCK_OLD:-false}
ENABLE_ROLLOUT_ROUTING_REPLAY=${ENABLE_ROLLOUT_ROUTING_REPLAY:-true}
if [[ ${LOGPROB_DECOMPOSITION_INTERVAL:-0} =~ ^[1-9][0-9]*$ && ${ROUTING_REPLAY_MODE} == disabled && ${TRAINER_MODE} != fully_async ]]; then
    # Request rollout route metadata for diagnostic forwards; leave Actor training mode unchanged.
    ENABLE_ROLLOUT_ROUTING_REPLAY=true
fi
ENABLE_ROUTING_DRIFT_METRIC=${ENABLE_ROUTING_DRIFT_METRIC:-false}
ENABLE_ROUTER_LOGIT_METRICS=${ENABLE_ROUTER_LOGIT_METRICS:-false}
# MoE diagnostics: first optimizer update, then every N updates.
# Independent module globs; [] disables a family. Only updates keep CPU snapshots.
PARAMETER_METRICS_INTERVAL=${PARAMETER_METRICS_INTERVAL:-1}
PARAMETER_METRICS_INCLUDE=${PARAMETER_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
GRADIENT_METRICS_INCLUDE=${GRADIENT_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
UPDATE_METRICS_INCLUDE=${UPDATE_METRICS_INCLUDE:-'["*.mlp", "*.mlp.*"]'}
HIDDEN_STATE_METRICS_INTERVAL=${HIDDEN_STATE_METRICS_INTERVAL:-${PARAMETER_METRICS_INTERVAL}}
HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}
ENABLE_RSPO=${ENABLE_RSPO:-false}
RSPO_GAMMA_MIN=${RSPO_GAMMA_MIN:-0.8}
# Explicit actor-only Hydra overrides; workers do not read these from YAML env resolvers.
ROUTING_REWEIGHT_ENABLED=${ROUTING_REWEIGHT_ENABLED:-false}
ROUTING_REWEIGHT_MODE=${ROUTING_REWEIGHT_MODE:-none}
ROUTING_REWEIGHT_SYSTEM_ALPHA=${ROUTING_REWEIGHT_SYSTEM_ALPHA:-1.0}
ROUTING_REWEIGHT_POLICY_BETA=${ROUTING_REWEIGHT_POLICY_BETA:-1.0}
ROUTING_REWEIGHT_POLICY_ANCHOR=${ROUTING_REWEIGHT_POLICY_ANCHOR:-megatron_old}
ROUTING_REWEIGHT_GAMMA_MIN=${ROUTING_REWEIGHT_GAMMA_MIN:-null}
# Log-only π_new vs π_old router drift (Eq. 5-7 of arXiv:2510.23027), stability/router_drift_policy/* metrics.
# Requires old-logprob recompute (no rollout_correction bypass_mode); compatible with RSPO.
# Keep the previous environment variable as a fallback for external launchers.
ENABLE_POLICY_ROUTER_DRIFT=${ENABLE_POLICY_ROUTER_DRIFT:-${ENABLE_PINEW_PIOLD_DRIFT:-false}}
if [ -z "$ENABLE_ROLLOUT_ROUTING_REPLAY" ]; then
    if [[ "$ROUTING_REPLAY_MODE" == R3 || "$ROUTING_REPLAY_MODE" == R2.5 ]]; then
        ENABLE_ROLLOUT_ROUTING_REPLAY=True
    else
        ENABLE_ROLLOUT_ROUTING_REPLAY=False
    fi
fi

###################################### Training Settings ######################################
adv_estimator=${ADV_ESTIMATOR:-grpo}
# DAPO: 默认按 acc 过滤组内得分完全相同的 prompt（含全对/全错），并补采样。
# 关闭：FILTER_GROUPS_ENABLE=false；奖励函数需返回 acc，或改用 FILTER_GROUPS_METRIC=reward。
filter_groups_enable=${FILTER_GROUPS_ENABLE:-true}
filter_groups_metric=${FILTER_GROUPS_METRIC:-acc}
# Bound DAPO filtering per global step; keep subsequent finished groups once exhausted. 0 disables the cap.
filter_groups_max_filtered_prompts_per_step=${FILTER_GROUPS_MAX_FILTERED_PROMPTS_PER_STEP:-${train_batch_size}}
policy_loss_mode=${POLICY_LOSS_MODE:-"vanilla"}
loss_agg_mode=${LOSS_AGG_MODE:-"token-mean"}

kl_coef=${KL_COEF:-0.0}
use_kl_in_reward=${USE_KL_IN_REWARD:-False}
use_kl_loss=${USE_KL_LOSS:-True}
kl_loss_coef=${KL_LOSS_COEF:-0.1}

#clip setting
#grpo
# clip_ratio_low=0.2
# clip_ratio_high=0.2
# clip_ratio_c=3.0
#gspo
clip_ratio_low=${CLIP_RATIO_LOW:-0.2}
clip_ratio_high=${CLIP_RATIO_HIGH:-0.28}


########################### Run Name ###########################
model_name=${MODEL_NAME:-qwen3}
RUN_NAME=${RUN_NAME:-$model_name}
[[ -n "${RUN_PREFIX:-}" ]] && RUN_NAME="${RUN_PREFIX}_${model_name}"

# policy loss & ADV method
if [[ "$policy_loss_mode" = "vanilla" ]]; then
    if [ "$adv_estimator" = "gae" ]; then
        RUN_NAME="${RUN_NAME}_ppo"
    else
        RUN_NAME="${RUN_NAME}_${adv_estimator}"
    fi
else
    RUN_NAME="${RUN_NAME}_ADV${adv_estimator}_PL${policy_loss_mode}"
fi

# R3
[[ "$ROUTING_REPLAY_MODE" != "disabled" ]] && RUN_NAME+="_${ROUTING_REPLAY_MODE}"
if [[ "$ROUTING_REPLAY_MODE" == R2.5 ]]; then
    RUN_NAME+="_m${ROUTING_REPLAY_MARGIN}_lock${ROUTING_REPLAY_LOCK_OLD}"
fi
[[ "$ENABLE_RSPO" = "true" ]] && RUN_NAME+="_RSPOg${RSPO_GAMMA_MIN}"
[[ "${ENABLE_POLICY_ROUTER_DRIFT,,}" = "true" ]] && RUN_NAME+="_piDrift"
if [[ -n "${LOAD_BALANCE_TYPE:-}" ]]; then
    if [[ "${LOAD_BALANCE_TYPE:-}" == "*kl*" ]]; then
        RUN_NAME+="_lbKl_aux${MOE_AUX_LOSS_COEFF}"
    elif [[ "${LOAD_BALANCE_TYPE:-}" == "*aux*" ]]; then
        RUN_NAME+="_lbg_aux${MOE_AUX_LOSS_COEFF}"
    else 
        RUN_NAME+="_lb${LOAD_BALANCE_TYPE:0:1}_aux${MOE_AUX_LOSS_COEFF}"
    fi
fi

# Async
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    : "${ACTOR_NNODES:?ACTOR_NNODES is required}"
    : "${ROLLOUT_NNODES:?ROLLOUT_NNODES is required}"
    
    RUN_NAME+="a${ACTOR_NNODES}r${ROLLOUT_NNODES}"
fi

# Parallel
PARALLEL_NAME=""
[[ "$actor_pp"  != "1" ]] && PARALLEL_NAME+="pp${actor_pp}"
[[ "$actor_vpp"  != "1" ]] && PARALLEL_NAME+="vp${actor_vpp}"
[[ "$actor_tp"  != "1" ]] && PARALLEL_NAME+="tp${actor_tp}"
[[ "$actor_cp"  != "1" ]] && PARALLEL_NAME+="cp${actor_cp}"
[[ "$actor_ep"  != "1" ]] && PARALLEL_NAME+="ep${actor_ep}"
[[ "$actor_etp" != "1" ]] && PARALLEL_NAME+="etp${actor_etp}"

ROLLOUT_NAME="ut${ROLLOUT_GPU_MEM_UTIL}"
LENGTH_NAME="pl$((max_prompt_length / 1024))rl$((max_response_length / 1024))"

world_size=$(($NNODES * 8))
RUN_NAME="${RUN_NAME}_${PARALLEL_NAME}_${LENGTH_NAME}_${ROLLOUT_NAME}_g${world_size}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-${RUN_NAME}}"
VERL_OUTPUT_DIR=${VERL_OUTPUT_DIR:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/output"}
# 多机时各节点本地 time_stamp 不同（启动差 1 秒就分裂成多个目录）。
# head(rank0) 把时间戳写到共享盘上的固定文件，worker(rank>0) 读它，保证全集群
# 用同一个时间戳 → LOG_DIR 一致。单机直接用本地 time_stamp。
if [[ "$config_check" == false && "$MULTI_NODE" == 1 ]]; then
    STAMP_FILE="${VERL_OUTPUT_DIR}/stamp/.${AFO_APPID:-$master_addr}.stamp"
    mkdir -p "${VERL_OUTPUT_DIR}/stamp"
    if [ "$node_rank" = "0" ]; then
        mkdir -p "${VERL_OUTPUT_DIR}"
        echo "${time_stamp}" > "${STAMP_FILE}.tmp"
        mv "${STAMP_FILE}.tmp" "${STAMP_FILE}"
        shared_stamp="${time_stamp}"
    else
        shared_stamp=""
        for _ in $(seq 1 30); do
            [ -f "${STAMP_FILE}" ] && { shared_stamp=$(cat "${STAMP_FILE}"); break; }
            sleep 2
        done
        if [[ -z $shared_stamp ]]; then
            echo "Timed out waiting for head timestamp in $STAMP_FILE" >&2
            exit 1
        fi
    fi
    exp_name="${shared_stamp}_${RUN_NAME}${AFO_APPID:+_${AFO_APPID}}"
else
    exp_name="${time_stamp}_${RUN_NAME}"
    [[ -n "${AFO_APPID:-}" ]] && exp_name+="_${AFO_APPID}"
fi

project_name=${PROJECT_NAME:-${WANDB_PROJECT:-MoE_RL}}

# Mirror experiment metadata only when the corresponding SwanLab variable is unset.
# Explicit empty values (e.g. SWANLAB_TAGS="") intentionally suppress inheritance.
export SWANLAB_PROJ_NAME="${SWANLAB_PROJ_NAME-${project_name}}"
export SWANLAB_EXP_NAME="${SWANLAB_EXP_NAME-${WANDB_RUN_NAME}}"
export SWANLAB_TAGS="${SWANLAB_TAGS-${WANDB_TAGS-}}"
export SWANLAB_GROUP="${SWANLAB_GROUP-${WANDB_RUN_GROUP-}}"
export SWANLAB_JOB_TYPE="${SWANLAB_JOB_TYPE-${WANDB_JOB_TYPE-}}"
export SWANLAB_DESCRIPTION="${SWANLAB_DESCRIPTION-${WANDB_NOTES-}}"
export SWANLAB_WORKSPACE="${SWANLAB_WORKSPACE-${WANDB_ENTITY-}}"


VERL_DIR="$verl_root"
RUNTIME_ENV=${RUNTIME_ENV:-"${VERL_DIR}/verl/trainer/runtime_env.yaml"}

RAY_DATA_HOME=${RAY_DATA_HOME:-"${HOME}/verl"}
MODEL_PATH=${MODEL_PATH:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507}
DIST_CKPT_PATH=${DIST_CKPT_PATH-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/models/Qwen3-30B-A3B-Instruct-2507-mcore"}
# Explicitly empty path: load HF weights through Megatron Bridge.
# Unset path: preserve the default Qwen3 MCore checkpoint for existing experiments.
if [[ -n "$DIST_CKPT_PATH" ]]; then
    USE_DIST_CHECKPOINTING=True
    echo "Loading MCore checkpoint: $DIST_CKPT_PATH"
else
    USE_DIST_CHECKPOINTING=False
    echo "Loading HF weights through Megatron Bridge: $MODEL_PATH"
fi

LOG_DIR=${VERL_OUTPUT_DIR}/${exp_name}
CKPTS_DIR=${LOG_DIR}/checkpoint
export TENSORBOARD_DIR="${LOG_DIR}/tensorboard_logs"
export WANDB_DIR="${LOG_DIR}"
# Export before ray start so the driver and V1 trainer inherit this on every node.
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${SWANLAB_LOGDIR:-${LOG_DIR}/swanlog}}"
ROLLOUT_DATA_DIR="${LOG_DIR}/rollout_data"
VAL_DATA_DIR="${LOG_DIR}/val_data"

# Ray/训练日志统一归到 LOG_DIR/ray_logs/：
#   driver.log              - ray job driver stdout（训练主输出，实时可 tail）
#   session/                - 软链到 /tmp/ray/session_latest/logs（ray 进程日志，训练中可见）
#   worker_N_bootstrap.log  - 各 worker 节点启动 env dump（替代重复的 log_rankN.log）
# rank0 仍保留 log_rank0.log 作为本节点启动记录（env dump + train cmd + nvidia-smi）。
# Ray logs stay on each node; this template does not stream or persist copies.
# DRIVER_LOG="${RAY_LOGS_DIR}/driver.log"
LOG_FILE=${LOG_DIR}/log_rank${node_rank}.log

# 预先创建输出目录（重定向到 LOG_DIR 时父目录必须存在）
if [[ $config_check == false ]]; then
    mkdir -p "${CKPTS_DIR}" "${TENSORBOARD_DIR}" "${ROLLOUT_DATA_DIR}" "${VAL_DATA_DIR}"
    echo "LOG_DIR: ${LOG_DIR}"
    if [[ -n ${DEBUG:-} ]]; then
        export NCCL_DEBUG_FILE="${LOG_DIR}/nccl/nccl.%h.%p.log"
        mkdir -p "${LOG_DIR}/nccl"
    fi
fi

########################### parameter arrays ###########################

# ----- data -----
DATA=(
    data.shuffle=${DATA_SHUFFLE:-True}
    data.trust_remote_code=${TRUST_REMOTE_CODE:-False}

    data.train_files="$TRAIN_DATA_PATH"
    data.val_files="$VAL_FILES"

    data.prompt_key=prompt
    data.truncation='left'
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.train_batch_size=${train_batch_size}
    # data.filter_overlong_prompts=True
    # data.filter_overlong_prompts_workers=1
)

# ENABLE_THINKING=True/False 时才下发 thinking 相关 override（见上方变量定义处注释）
if [ -n "${ENABLE_THINKING}" ]; then
    DATA+=(
        "data.enable_thinking=${ENABLE_THINKING}"
        "+data.apply_chat_template_kwargs.enable_thinking=${ENABLE_THINKING}"
    )
fi

# ----- algorithm -----
ALGORITHM=(
    algorithm.adv_estimator=${adv_estimator}
    algorithm.filter_groups.enable=${filter_groups_enable}
    algorithm.filter_groups.metric=${filter_groups_metric}
    algorithm.filter_groups.max_filtered_prompts_per_step=${filter_groups_max_filtered_prompts_per_step}
    algorithm.kl_ctrl.kl_coef=${kl_coef}
    algorithm.use_kl_in_reward=${use_kl_in_reward}
    # algorithm.norm_adv_by_std_in_grpo=${norm_adv_by_std_in_grpo:-True}
)

# ----- Rollout Correction (TIS / MIS / RS) -----
# 默认全 null = 关闭（不影响现有实验）。详见 docs/algo/rollout_corr.md。
# 需 rollout.calculate_log_probs=True（模板已开），decoupled 模式复用 old/rollout log prob，无需额外 forward。
# TIS 最常用：ROLLOUT_IS=sequence + ROLLOUT_IS_THRESHOLD=2.0
#   = RolloutCorrectionConfig.decoupled_seq_is()（Seq-TIS，decoupled 3-policy 模式）
#   ROLLOUT_IS=token 则为 Token-TIS；bypass 模式另需 BYPASS_MODE=true + POLICY_LOSS_MODE=bypass_mode。
_enable_rollout_corr=false
{ [ -n "${ROLLOUT_IS:-}" ] && [ "${ROLLOUT_IS}" != "null" ]; } && _enable_rollout_corr=true
{ [ -n "${ROLLOUT_RS:-}" ] && [ "${ROLLOUT_RS}" != "null" ]; } && _enable_rollout_corr=true
if [ "$_enable_rollout_corr" = "true" ]; then
    ALGORITHM+=(
        algorithm.rollout_correction.rollout_is=${ROLLOUT_IS:-null}
        "algorithm.rollout_correction.rollout_is_threshold='${ROLLOUT_IS_THRESHOLD:-2.0}'"
        algorithm.rollout_correction.rollout_rs=${ROLLOUT_RS:-null}
        algorithm.rollout_correction.loss_type=${ROLLOUT_CORR_LOSS_TYPE:-ppo_clip}
        algorithm.rollout_correction.rollout_is_batch_normalize=${ROLLOUT_IS_BATCH_NORMALIZE:-false}
    )
    if [ -n "${ROLLOUT_RS_THRESHOLD:-}" ] && [ "${ROLLOUT_RS_THRESHOLD}" != "null" ]; then
        ALGORITHM+=(algorithm.rollout_correction.rollout_rs_threshold=${ROLLOUT_RS_THRESHOLD})
    fi
fi

# Bypass can also be used without IS/RS (rollout log probs as the PPO anchor).
if [ -n "${BYPASS_MODE:-}" ]; then
    ALGORITHM+=(algorithm.rollout_correction.bypass_mode=${BYPASS_MODE})
fi

# ----- actor_rollout_ref.model -----
MODEL=(
    actor_rollout_ref.model.path="$MODEL_PATH"
    actor_rollout_ref.model.trust_remote_code=${TRUST_REMOTE_CODE:-False}
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.use_fused_kernels=True
)

# ----- actor_rollout_ref.actor -----
ACTOR=(
    actor_rollout_ref.actor.policy_loss.loss_mode=${policy_loss_mode}
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode}
    actor_rollout_ref.actor.optim.lr=${actor_lr}
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=${lr_warmup_steps_ratio}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size_per_gpu}
    actor_rollout_ref.actor.use_dynamic_bsz=${actor_use_dynamic_bsz}
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_UPDATE_MAX_TOKEN_LEN_PER_GPU:-$ppo_max_token_len_per_gpu}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss}
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef}
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low}
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high}
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.checkpoint.save_contents='["model","extra"]'
)

# Optional optimizer settings supplied by experiment scripts.
if [[ ${OPTIMIZER_CPU_OFFLOAD,,} == true ]]; then
    ACTOR+=(
        +actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_cpu_offload=True
        "+actor_rollout_ref.actor.optim.override_optimizer_config.optimizer_offload_fraction=${OPTIMIZER_OFFLOAD_FRACTION}"
        # Let the hybrid optimizer keep the offloaded FP32 master weights on CPU.
        actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True
    )
fi
if [ -n "${ACTOR_OPTIMIZER:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.optimizer=${ACTOR_OPTIMIZER})
fi
if [ -n "${USE_LAYER_WISE_DISTRIBUTED_OPTIMIZER:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.use_layer_wise_distributed_optimizer=${USE_LAYER_WISE_DISTRIBUTED_OPTIMIZER})
fi
if [ -n "${MUON_MATCH_ADAMW_UPDATE_RMS:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.muon_match_adamw_update_rms=${MUON_MATCH_ADAMW_UPDATE_RMS})
fi
if [ -n "${MUON_SCALE_MODE:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.muon_scale_mode=${MUON_SCALE_MODE})
fi
if [ -n "${MUON_MOMENTUM:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.muon_momentum=${MUON_MOMENTUM})
fi
if [ -n "${MUON_NESTEROV:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.muon_nesterov=${MUON_NESTEROV})
fi
if [ -n "${MUON_NUM_NS_STEPS:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.muon_num_ns_steps=${MUON_NUM_NS_STEPS})
fi
if [ -n "${MUON_COEFFICIENT_TYPE:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.muon_coefficient_type=${MUON_COEFFICIENT_TYPE})
fi
if [ -n "${MUON_SCALAR_OPTIMIZER:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.muon_scalar_optimizer=${MUON_SCALAR_OPTIMIZER})
fi
if [ -n "${MUON_TP_MODE:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.muon_tp_mode=${MUON_TP_MODE})
fi
if [ -n "${MUON_SPLIT_QKV:-}" ]; then
    ACTOR+=(actor_rollout_ref.actor.optim.muon_split_qkv=${MUON_SPLIT_QKV})
fi

# ----- actor_rollout_ref.actor.megatron -----
ACTOR_MEGATRON=(
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=${actor_pp}
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=${actor_tp}
    actor_rollout_ref.actor.megatron.context_parallel_size=${actor_cp}
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=${actor_ep}
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=${actor_etp}
    actor_rollout_ref.actor.megatron.use_mbridge=True
    actor_rollout_ref.actor.megatron.router_replay.mode=${ROUTING_REPLAY_MODE}
    actor_rollout_ref.actor.megatron.router_replay.margin=${ROUTING_REPLAY_MARGIN}
    actor_rollout_ref.actor.megatron.router_replay.lock_old=${ROUTING_REPLAY_LOCK_OLD}
    actor_rollout_ref.actor.megatron.router_replay.drift_metric=${ENABLE_ROUTING_DRIFT_METRIC}
    actor_rollout_ref.actor.megatron.router_replay.router_logit_metrics=${ENABLE_ROUTER_LOGIT_METRICS}
    actor_rollout_ref.actor.megatron.parameter_metrics_interval=${PARAMETER_METRICS_INTERVAL}
    "actor_rollout_ref.actor.megatron.parameter_metrics_include=${PARAMETER_METRICS_INCLUDE}"
    "actor_rollout_ref.actor.megatron.gradient_metrics_include=${GRADIENT_METRICS_INCLUDE}"
    "actor_rollout_ref.actor.megatron.update_metrics_include=${UPDATE_METRICS_INCLUDE}"
    actor_rollout_ref.actor.megatron.hidden_state_metrics_interval=${HIDDEN_STATE_METRICS_INTERVAL}
    "actor_rollout_ref.actor.megatron.hidden_state_metrics_include=${HIDDEN_STATE_METRICS_INCLUDE}"
    actor_rollout_ref.actor.megatron.router_replay.rspo_enabled=${ENABLE_RSPO}
    actor_rollout_ref.actor.megatron.router_replay.rspo_gamma_min=${RSPO_GAMMA_MIN}
    actor_rollout_ref.actor.megatron.router_replay.routing_reweight.enabled=${ROUTING_REWEIGHT_ENABLED}
    actor_rollout_ref.actor.megatron.router_replay.routing_reweight.mode=${ROUTING_REWEIGHT_MODE}
    actor_rollout_ref.actor.megatron.router_replay.routing_reweight.system_alpha=${ROUTING_REWEIGHT_SYSTEM_ALPHA}
    actor_rollout_ref.actor.megatron.router_replay.routing_reweight.policy_beta=${ROUTING_REWEIGHT_POLICY_BETA}
    actor_rollout_ref.actor.megatron.router_replay.routing_reweight.policy_anchor=${ROUTING_REWEIGHT_POLICY_ANCHOR}
    actor_rollout_ref.actor.megatron.router_replay.routing_reweight.gamma_min=${ROUTING_REWEIGHT_GAMMA_MIN}
    actor_rollout_ref.actor.megatron.router_replay.regret_is_enabled=${ENABLE_REGRET_IS:-false}
    actor_rollout_ref.actor.megatron.router_replay.regret_is_lambda=${REGRET_IS_LAMBDA:-0.01}
    actor_rollout_ref.actor.megatron.router_replay.regret_is_min_weight=${REGRET_IS_MIN_WEIGHT:-0.05}
    actor_rollout_ref.actor.megatron.router_replay.token_dropout_enabled=${ENABLE_REPLAY_TOKEN_DROPOUT:-false}
    actor_rollout_ref.actor.megatron.router_replay.token_dropout_max_layer_mismatch_ratio=${TOKEN_DROPOUT_MAX_LAYER_MISMATCH_RATIO:-0.0}
    actor_rollout_ref.actor.megatron.router_replay.pinew_piold_drift_enabled=${ENABLE_POLICY_ROUTER_DRIFT}
    actor_rollout_ref.actor.megatron.use_dist_checkpointing=${USE_DIST_CHECKPOINTING}
    actor_rollout_ref.actor.megatron.dist_checkpointing_path=${DIST_CKPT_PATH}
    actor_rollout_ref.actor.megatron.param_offload=${PARAM_OFFLOAD}    
    actor_rollout_ref.actor.megatron.optimizer_offload=${OPTIMIZER_OFFLOAD}
    +actor_rollout_ref.actor.optim.override_optimizer_config.overlap_cpu_optimizer_d2h_h2d=True

    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_dtype=fp32
    +actor_rollout_ref.actor.megatron.override_transformer_config.bias_activation_fusion=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.apply_rope_fusion=False
    +actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=block
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full
    +actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=32
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_permute_fusion=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.cross_entropy_loss_fusion=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.cross_entropy_fusion_impl=te
    +actor_rollout_ref.actor.megatron.override_transformer_config.use_fused_weighted_squared_relu=True
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_fusion=True

    # ----- MoE load-balance metrics (monitoring only, not a loss term) -----
    # Log actor/moe/* and rollout/moe/* every N global steps. 0 = off.
    actor_rollout_ref.actor.moe_load_balance_metrics_interval=${MOE_LB_METRICS_INTERVAL:-2}
    actor_rollout_ref.rollout.moe_load_balance_metrics_interval=${MOE_LB_METRICS_INTERVAL:-2}

    # +actor_rollout_ref.actor.megatron.override_ddp_config.overlap_grad_reduce=True
    # +actor_rollout_ref.actor.megatron.override_ddp_config.overlap_param_gather=True
    # +actor_rollout_ref.actor.megatron.override_transformer_config.fused_single_qkv_rope=True
)

# DeepEP V1 on these 8-way NVLink A100 nodes supports node-local ETP x EP groups.
a100_deepep_compatible() {
    case $((actor_etp * actor_ep)) in
        2|4|8) ;;
        *) return 1 ;;
    esac
    # A config preview on the submission host targets the training nodes.
    if [[ $config_check == false ]]; then
        [[ $(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | sort -u) == 8.0 ]] || return 1
    fi
    [[ -r "$MODEL_PATH/config.json" ]] || return 1
    python - "$MODEL_PATH/config.json" "$actor_ep" "$actor_etp" <<'PY_DEEPEP'
import json
import sys

with open(sys.argv[1]) as f:
    config = json.load(f)
config = config.get("text_config", config)
experts = config.get("num_experts") or config.get("n_routed_experts") or config.get("num_local_experts", 0)
topk = config.get("num_experts_per_tok", 0)
ep, etp = map(int, sys.argv[2:])
# V1 intranode kernels allow 128 local experts and 32 indices per token.
sys.exit(0 if 0 < experts <= 128 * ep and experts % ep == 0 and 0 < topk * etp <= 32 else 1)
PY_DEEPEP
}
if [[ ${ENABLE_DEEPEP:-1} == 1 ]] && a100_deepep_compatible; then
    ACTOR_MEGATRON+=(
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_token_dispatcher_type=flex
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_flex_dispatcher_backend=deepep
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_deepep_num_sms=20
    )
fi

[[ "$actor_vpp" -gt 1 ]] && ACTOR_MEGATRON+=(actor_rollout_ref.actor.megatron.virtual_pipeline_model_parallel_size=${actor_vpp}) 

if [ -n "${LOAD_BALANCE_TYPE:-}" ]; then
    ACTOR_MEGATRON+=(
        # ++actor_rollout_ref.actor.megatron.override_mcore_model_config.moe_config.freeze_moe_router=true
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_load_balancing_type=${LOAD_BALANCE_TYPE}
        +actor_rollout_ref.actor.megatron.override_transformer_config.moe_aux_loss_coeff=${MOE_AUX_LOSS_COEFF}
    )
    # sym_kl variants need three extra hyperparams and require
    # moe_router_score_function in {softmax, sigmoid} (enforced by mcore).
    if [[ "${LOAD_BALANCE_TYPE}" == *kl* ]]; then
        MOE_AUX_LOSS_COEFF=${MOE_AUX_LOSS_COEFF:-0.001}      # total aux-loss weight (Qwen3-30B-A3B HF default ~0.001)
        MOE_SYM_KL_RHO=${MOE_SYM_KL_RHO:-0.05}               # sym_kl only: per-expert hard-load floor (rho/E)
        MOE_SYM_KL_COEFF_CLIP=${MOE_SYM_KL_COEFF_CLIP:-20.0} # sym_kl only: abs clamp on gradient-proxy coeff
        MOE_SYM_KL_BETA=${MOE_SYM_KL_BETA:-0.5}              # sym_kl only: weight on KL(load||uniform); rev KL gets 1-beta
        ACTOR_MEGATRON+=(
            +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_sym_kl_loss_rho=${MOE_SYM_KL_RHO}
            +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_sym_kl_loss_coeff_clip=${MOE_SYM_KL_COEFF_CLIP}
            +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_sym_kl_loss_beta=${MOE_SYM_KL_BETA}
        )
    fi
fi

# ----- actor_rollout_ref.rollout -----
ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu}
    actor_rollout_ref.rollout.data_parallel_size=${rollout_dp}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp}
    actor_rollout_ref.rollout.expert_parallel_size=${rollout_ep}
    actor_rollout_ref.rollout.mode=async
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.multi_stage_wake_up=True
    actor_rollout_ref.rollout.enable_rollout_routing_replay=${ENABLE_ROLLOUT_ROUTING_REPLAY}
    actor_rollout_ref.rollout.n=${rollout_n}
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.temperature=0.6
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95
    actor_rollout_ref.rollout.val_kwargs.n=2
    actor_rollout_ref.rollout.max_num_batched_tokens=$(((max_prompt_length + max_response_length) * $log_prob_micro_batch_size_per_gpu ))
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${rollout_log_prob_use_dynamic_bsz}
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu}
    actor_rollout_ref.rollout.skip_tokenizer_init=True
    actor_rollout_ref.rollout.scheduling_policy=${ROLLOUT_SCHEDULING_POLICY:-fcfs}
)

# ----- actor_rollout_ref.ref -----
REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${log_prob_micro_batch_size_per_gpu}
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${ref_log_prob_use_dynamic_bsz}
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${log_prob_max_token_len_per_gpu}
    actor_rollout_ref.ref.megatron.pipeline_model_parallel_size=${actor_pp}
    actor_rollout_ref.ref.megatron.tensor_model_parallel_size=${actor_tp}
    actor_rollout_ref.ref.megatron.context_parallel_size=${actor_cp}
    actor_rollout_ref.ref.megatron.expert_model_parallel_size=${actor_ep}
    actor_rollout_ref.ref.megatron.expert_tensor_parallel_size=${actor_etp}
    actor_rollout_ref.ref.megatron.param_offload=${REF_PARAM_OFFLOAD}
    actor_rollout_ref.ref.megatron.use_dist_checkpointing=${USE_DIST_CHECKPOINTING}
    actor_rollout_ref.ref.megatron.dist_checkpointing_path=${DIST_CKPT_PATH}
)

[[ "$actor_vpp" -gt 1 ]] && REF+=(actor_rollout_ref.ref.megatron.virtual_pipeline_model_parallel_size=${actor_vpp}) 

# ----- reward -----
REWARD=()
if [[ -n ${THINK_FORMAT_PENALTY:-} ]]; then
    REWARD+=("+reward.reward_kwargs.think_format_penalty=${THINK_FORMAT_PENALTY}")
fi
soft_overlong_punishment=${SOFT_OVERLONG_PUNISHMENT:-false}
if [[ ${soft_overlong_punishment,,} == true ]]; then
    # DAPO subtracts up to 1 reward point over the final quarter of the response budget.
    REWARD+=(
        reward.reward_manager.name=dapo
        '+reward.reward_kwargs.max_resp_len=${data.max_response_length}'
        +reward.reward_kwargs.overlong_buffer_cfg.enable=true
        "+reward.reward_kwargs.overlong_buffer_cfg.len=$(((max_response_length + 3) / 4))"
        +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0
        +reward.reward_kwargs.overlong_buffer_cfg.log=true
    )
fi
if [ -n "${custom_reward_function_path:-}" ]; then
    REWARD+=(
        reward.custom_reward_function.path="${custom_reward_function_path}"
    )
fi

# ----- trainer -----
TRAINER=(
    trainer.critic_warmup=0
    trainer.use_v1=true
    trainer.balance_batch=${trainer_balance_batch}
    trainer.logger="${TRACKING_LOGGERS}"
    trainer.project_name="${project_name}"
    trainer.experiment_name="${exp_name}"
    trainer.n_gpus_per_node=8
    trainer.nnodes="${NNODES}"
    trainer.save_freq="${SAVE_FREQ}"
    trainer.test_freq=${test_freq}
    trainer.default_local_dir="${CKPTS_DIR}"
    +trainer.rollout_data_dir="${ROLLOUT_DATA_DIR}"
    +trainer.validation_data_dir="${VAL_DATA_DIR}"
    trainer.resume_mode=auto
)

# ----- separate async resource allocation and weight synchronization -----
if [[ "${TRAINER_MODE}" == "separate_async" ]]; then
    if (( ppo_mini_batch_size <= 0 || train_batch_size < ppo_mini_batch_size || train_batch_size % ppo_mini_batch_size != 0 )); then
        echo "TRAIN_BATCH_SIZE must be a positive multiple of PPO_MINI_BATCH_SIZE" >&2
        exit 1
    fi
    PARAMETER_SYNC_STEP=${PARAMETER_SYNC_STEP:-$((train_batch_size / ppo_mini_batch_size))}
    echo "separate_async: actor=${ACTOR_NNODES}x8 rollout=${ROLLOUT_NNODES}x8 batch=${train_batch_size}x${rollout_n} sync_step=${PARAMETER_SYNC_STEP}"
    nixl_site="${VERL_NIXL_SITE:-$VERL_DIR/verl_workspace/envs/nixl1.5.2-mooncake0.3.14-kimi0.4.3rc0/site}"
    export PYTHONPATH="$nixl_site${PYTHONPATH:+:$PYTHONPATH}" 
    EXTRA+=(
        "trainer.nnodes=${ACTOR_NNODES}"
        'actor_rollout_ref.hybrid_engine=${trainer.v1.separate_async.hybrid_rollout.enable_switch}'
        "actor_rollout_ref.rollout.nnodes=${ROLLOUT_NNODES}"
        "actor_rollout_ref.rollout.checkpoint_engine.backend=nixl"
        "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${UPDATE_WEIGHTS_BUCKET_MEGABYTES:-512}"
        "actor_rollout_ref.rollout.standalone_gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}"
        "trainer.v1.separate_async.hybrid_rollout.enable_switch=${HYBRID_ROLLOUT_ENABLE_SWITCH:-false}"
        "trainer.v1.separate_async.parameter_sync_step=${PARAMETER_SYNC_STEP}"
        # Extra train batches to submit to rollout at startup.
        "trainer.v1.separate_async.num_warmup_batches=${NUM_WARMUP_BATCHES:-1}"
        # Experimental: score the whole sync cycle at old weights before the first actor update.
        "trainer.v1.separate_async.precompute_old_log_probs=${PRECOMPUTE_OLD_LOG_PROBS:-false}"
        "++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform"
        "++actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1"
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=true"
        "actor_rollout_ref.rollout.ray_actor_max_concurrency=16384"
    )
    if [[ -n "${MAX_OFF_POLICY_THRESHOLD:-}" ]]; then
        EXTRA+=("trainer.v1.sampler.max_off_policy_threshold=${MAX_OFF_POLICY_THRESHOLD}")
    fi
fi
# Horizontally: steps take priority over epochs; if neither is set, default to 500 steps
if [ -n "${total_training_steps}" ]; then
    TRAINER+=(trainer.total_training_steps=${total_training_steps})
elif [ -n "${total_training_epochs}" ]; then
    TRAINER+=(trainer.total_epochs=${total_training_epochs})
else
    TRAINER+=(trainer.total_training_steps=500)
fi

EXTRA+=(
    # 每节点工具/奖励评测共用的 CPU 槽位；显式传给所有 Ray actor，避免远程节点漏掉环境变量。
    "++ray_kwargs.ray_init.runtime_env.env_vars.CODECONTESTS_LOCAL_CONCURRENCY='${CODECONTESTS_LOCAL_CONCURRENCY:-32}'"
    # PYTHONUNBUFFERED 改走 runtime_env.yaml 的 env_vars 注入（ray job submit --runtime-env），
    # 不再用 ++ray_kwargs.ray_init.runtime_env.env_vars.* —— 那会在 hydra struct 模式下与
    # main_ppo.py 运行时注入 TRANSFER_QUEUE_ENABLE 冲突（ConfigKeyError: not in struct）。
)

# Optional R3 log-probability decomposition diagnostics.
if [[ -n "${LOGPROB_DECOMPOSITION_INTERVAL:-}" ]]; then
    if [[ ${LOGPROB_DECOMPOSITION_INTERVAL} != 0 && ${ROUTING_REPLAY_MODE} != R3 &&
          ( ${TRAINER_MODE} == fully_async || ( ${ROUTING_REPLAY_MODE} != disabled && ${ROUTING_REPLAY_MODE} != R2.5 ) ) ]]; then
        echo "LOGPROB_DECOMPOSITION_INTERVAL requires ROUTING_REPLAY_MODE=R3, or disabled/R2.5 on V1" >&2
        exit 1
    fi
    EXTRA+=("actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval=${LOGPROB_DECOMPOSITION_INTERVAL}")
    if [[ "${TRAINER_MODE}" != "fully_async" ]]; then
        EXTRA+=("trainer.v1.logprob_decomposition_sample_fraction=${LOGPROB_DECOMPOSITION_SAMPLE_FRACTION:-0.125}")
    fi
fi

# TMax trial logs use the actual run directory selected above.
if [[ -n "${TMAX_AGENT_CONFIG:-}" ]]; then
    EXTRA+=("tmax.sandbox.log_dir='${LOG_DIR}/trials'")
fi

# Optional per-experiment vLLM throughput log.
if [[ "${VLLM_STATS_TO_FILE:-1}" == "1" ]]; then
    VLLM_STATS_CONFIG="${LOG_DIR}/vllm_logging_rank${node_rank}.json"
    if [[ ${config_check:-false} == false ]]; then
        cat > "${VLLM_STATS_CONFIG}" <<EOF
{
  "version": 1,
  "disable_existing_loggers": false,
  "formatters": {"plain": {"format": "%(asctime)s [pid=%(process)d] %(message)s"}},
  "handlers": {
    "console": {"class": "logging.StreamHandler", "formatter": "plain", "stream": "ext://sys.stdout"},
    "stats": {"class": "logging.FileHandler", "formatter": "plain", "filename": "${LOG_DIR}/rollout.log"}
  },
  "loggers": {
    "vllm": {"handlers": ["console"], "level": "INFO", "propagate": false},
    "vllm.v1.metrics.loggers": {"handlers": ["stats"], "level": "INFO", "propagate": false}
  }
}
EOF
    fi
    EXTRA+=(
        "++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_LOGGING_CONFIG_PATH='${VLLM_STATS_CONFIG}'"
        "actor_rollout_ref.rollout.disable_log_stats=false"
    )
fi


# ----- performance collection (opt-in per experiment) -----
PROFILE_ENABLE=${PROFILE_ENABLE:-false}
if [[ "${PROFILE_ENABLE}" == "true" ]]; then
    PROFILE_STEPS=${PROFILE_STEPS:-'[5]'}
    PROFILE_RANKS=${PROFILE_RANKS:-'[0]'}
    PROFILE_ROLLOUT_RANKS=${PROFILE_ROLLOUT_RANKS:-'[0]'}
    PROFILE_ALL_RANKS=${PROFILE_ALL_RANKS:-false}
    PROFILE_CONTENTS=${PROFILE_CONTENTS:-'[cpu,cuda,memory]'}
    PROFILE_GPU_INTERVAL_MS=${PROFILE_GPU_INTERVAL_MS:-500}
    PROFILE_SAVE_PATH="${LOG_DIR}/profile"
    if [[ ! "${PROFILE_GPU_INTERVAL_MS}" =~ ^[1-9][0-9]*$ ]]; then
        echo "PROFILE_GPU_INTERVAL_MS must be a positive integer" >&2
        exit 1
    fi
    EXTRA+=(
        "global_profiler.tool=torch"
        "global_profiler.steps=${PROFILE_STEPS}"
        "global_profiler.save_path='${PROFILE_SAVE_PATH}'"
        "global_profiler.relocate_results=true"
        "actor_rollout_ref.actor.profiler.enable=true"
        "actor_rollout_ref.actor.profiler.all_ranks=${PROFILE_ALL_RANKS}"
        "actor_rollout_ref.actor.profiler.ranks=${PROFILE_RANKS}"
        "actor_rollout_ref.actor.profiler.tool_config.torch.discrete=true"
        "actor_rollout_ref.actor.profiler.tool_config.torch.contents=${PROFILE_CONTENTS}"
        "actor_rollout_ref.rollout.profiler.enable=true"
        "actor_rollout_ref.rollout.profiler.all_ranks=${PROFILE_ALL_RANKS}"
        "actor_rollout_ref.rollout.profiler.ranks=${PROFILE_ROLLOUT_RANKS}"
        "actor_rollout_ref.rollout.profiler.tool_config.torch.discrete=true"
        "actor_rollout_ref.rollout.profiler.tool_config.torch.contents=${PROFILE_CONTENTS}"
        "trainer.log_gpu_util=true"
        "trainer.gpu_util_sample_interval=0.5"
    )
    # CSV records device memory (including vLLM's reserved KV cache), GPU util,
    # memory-controller util and power. Align timestamps with the Torch traces
    # to inspect each stage; async rollout overlaps training, so timing_s/gen
    # measures data waiting rather than the full inference duration.
    gpu_sample_file="${PROFILE_SAVE_PATH}/gpu/$(hostname)_$$.csv"
    if [[ $config_check == false ]] && command -v nvidia-smi >/dev/null 2>&1; then
        mkdir -p "${PROFILE_SAVE_PATH}/gpu"
        TZ=Asia/Shanghai nvidia-smi \
            --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw \
            --format=csv --loop-ms="${PROFILE_GPU_INTERVAL_MS}" \
            > "${gpu_sample_file}" 2> "${gpu_sample_file%.csv}.err" &
        gpu_sample_pid=$!
        stop_gpu_sampler() {
            kill "${gpu_sample_pid}" 2>/dev/null || true
            wait "${gpu_sample_pid}" 2>/dev/null || true
        }
        trap stop_gpu_sampler EXIT
        trap 'exit 130' INT
        trap 'exit 143' TERM
    else
        echo "WARNING: nvidia-smi unavailable; per-node GPU CSV collection disabled" >&2
    fi
    echo "Performance collection: steps=${PROFILE_STEPS}, traces=${PROFILE_SAVE_PATH}, GPU CSV=${gpu_sample_file}"
fi

TRAINER+=(
    trainer.val_before_train=${val_before_train}
)

if [ -n "${DEBUG:-}" ]; then
    # 注意：下面这些 ++ray_kwargs...env_vars.* 同样会触发 struct 冲突（transfer_queue.enable=True 时）。
    # 若需开 DEBUG，请把这些变量移到 verl/trainer/runtime_env.yaml 的 env_vars，或临时设
    # transfer_queue.enable=False。
    EXTRA+=(
        '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG="INFO"'
        '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG_SUBSYS="INIT,BOOTSTRAP,ENV,NET,SHM"'
        ++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_DEBUG_FILE="${LOG_DIR}/nccl/nccl.%h.%p.log"
        '++ray_kwargs.ray_init.runtime_env.env_vars.NCCL_SHM_DISABLE="1"'
        '++ray_kwargs.ray_init.runtime_env.env_vars.RAY_DEDUP_LOGS="0"'
        '++ray_kwargs.ray_init.runtime_env.env_vars.TRANSFER_QUEUE_ENABLE="1"'
    )
fi

# ----- ray profiling -----
RAY_PROF=(
    ray_kwargs.timeline_json_file="${LOG_DIR}/ray_timeline.json"
)

# Select the driver and its Hydra schema before either launch path consumes TRAIN_ARGS.
if [[ $TRAINER_MODE == fully_async ]]; then
    trainer_module=verl.experimental.fully_async_policy.fully_async_main
    VERL_CONFIG_PATH=${VERL_CONFIG_PATH:-"${VERL_DIR}/verl/experimental/fully_async_policy/config"}
    VERL_CONFIG_NAME=${VERL_CONFIG_NAME:-fully_async_ppo_megatron_trainer}
    sync_step=${PARAMETER_SYNC_STEP:-4}
    sync_cycles=${TOTAL_SYNC_CYCLES:-5}
    MODE_CONFIG=(
        transfer_queue.enable=false
        data.train_batch_size=0
        actor_rollout_ref.hybrid_engine=false
        actor_rollout_ref.model.use_fused_kernels=false
        'actor_rollout_ref.actor.use_rollout_log_probs=${algorithm.rollout_correction.bypass_mode}'
        actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform
        actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1
        "actor_rollout_ref.rollout.data_parallel_size=${ROLLOUT_DP:-1}"
        "actor_rollout_ref.rollout.expert_parallel_size=${ROLLOUT_EP:-1}"
        "actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=${UPDATE_WEIGHTS_BUCKET_MEGABYTES:-512}"
        actor_rollout_ref.rollout.val_kwargs.n=1
        "++reward.worker_env_vars.VERL_SKIP_RUNTIME_CACHE_ISOLATION='1'"
        trainer.resume_mode=disable
        "trainer.nnodes=${ACTOR_NNODES:-1}"
        "rollout.nnodes=${ROLLOUT_NNODES:-1}"
        "rollout.total_rollout_steps=$((ppo_mini_batch_size * sync_step * sync_cycles))"
        "async_training.trigger_parameter_sync_step=$sync_step"
        "async_training.staleness_threshold=${STALENESS_THRESHOLD:--1}"
        "async_training.concurrent_samples_per_replica=${CONCURRENT_SAMPLES_PER_REPLICA:-16}"
    )
    bypass_mode=${BYPASS_MODE:-true}
    if [[ ${bypass_mode,,} == true ]]; then
        MODE_CONFIG+=(actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode)
    fi
else
    trainer_module=verl.trainer.main_ppo
    VERL_CONFIG_PATH=${VERL_CONFIG_PATH:-"${VERL_DIR}/verl/trainer/config"}
    VERL_CONFIG_NAME=${VERL_CONFIG_NAME:-ppo_megatron_trainer.yaml}
    MODE_CONFIG=("trainer.v1.trainer_mode=$TRAINER_MODE" "+trainer.validation_pass_at_ks=[4,8]")
fi

TRAIN_ARGS=(
    python3 -m "$trainer_module"
    --config-path="${VERL_CONFIG_PATH}"
    --config-name="${VERL_CONFIG_NAME}"
    hydra.run.dir="${LOG_DIR}"
    "${DATA[@]}"
    "${ALGORITHM[@]}"
    "${MODEL[@]}"
    "${ACTOR[@]}"
    "${ACTOR_MEGATRON[@]}"
    "${ROLLOUT[@]}"
    "${REF[@]}"
    "${REWARD[@]}"
    "${TRAINER[@]}"
    "${RAY_PROF[@]}"
    "${EXTRA[@]}"
    "${MODE_CONFIG[@]}"
    "${EXPERIMENT_OVERRIDES[@]}"
)

if [[ $config_check == true ]]; then
    exec "${TRAIN_ARGS[@]}" --cfg job --resolve >&"$config_stdout"
fi


# run_v1 exports WORKERS and starts non-head scripts after the head readiness message.
# Defer its head probe to that message so both endpoints can join before training.
defer_comm_preflight=0
if [[ "$MULTI_NODE" == 1 && "$node_rank" == 0 && -n ${WORKERS:-} ]]; then
    defer_comm_preflight=1
else
    run_comm_preflight || echo "[comm_preflight] could not archive diagnostics"
fi

# Run after the shared timestamp is published, so workers do not time out
# waiting for it during a slow connectivity check on the head.
run_wandb_check 2>&1 | tee -a "${LOG_FILE}"

# Symlink the run dir into VERL_DIR/output for convenient viewing.
# NOTE: must not abort the job. On queues whose usergroup cannot write to
# VERL_DIR/output (e.g. yiyao -> hadoop-hmart-peisongpa writing into the
# hadoop-peisongpa-llm-dolphin tree) the link cannot be created here — in
# that case create it manually from an interactive shell that owns
# VERL_DIR/output, or use the one-time persistent `yiyao` symlink (see run.sh).
if [[ $node_rank != 0 || -e "${VERL_DIR}/output/${exp_name}" || -L "${VERL_DIR}/output/${exp_name}" ]]; then
    echo "Skip symlink on rank ${node_rank}: ${VERL_DIR}/output/${exp_name}"
elif [[ -w "${VERL_DIR}/output" ]]; then
    ln -s "${LOG_DIR}" "${VERL_DIR}/output/${exp_name}"
    echo "Created symlink: ${VERL_DIR}/output/${exp_name} -> ${LOG_DIR}"
else
    echo "WARN: ${VERL_DIR}/output not writable (usergroup=${USERGROUP:-?}); skip symlink. View logs at: ${LOG_DIR}"
fi

################## per-node bootstrap log
# Each node writes log_rank<N>.log in the shared run directory.

{
echo "===== env dump $(date) ====="
env | sed -E 's/^(SWANLAB_API_KEY|WANDB_API_KEY)=.*/\1=<redacted>/'
} >> "$LOG_FILE"

{
    echo "===== train cmd $(date) ====="
    printf '%q ' "${TRAIN_ARGS[@]}"
    echo
} >> "$LOG_FILE"

{
    echo "===== nvidia-smi $(date) ====="
    nvidia-smi
    echo
} >> "$LOG_FILE"

if [[ $node_rank == 0 ]]; then
    sed -E '/^[[:space:]#]*(export[[:space:]]+)?(WANDB_API_KEY|SWANLAB_API_KEY)=/d' \
        "$SCRIPT_PATH" > "$LOG_DIR/run_template_${AFO_APPID:-local}.sh"
fi

########################### launch ###########################
with_wandb_sync() (
    if [[ $node_rank != 0 || $wandb_live_sync != 1 ]]; then
        exec "$@"
    fi
    python3 -u -m scripts.hope.wandb_live_sync --follow-experiment "$LOG_DIR" >> "$LOG_DIR/wandb_sync.log" 2>&1 &
    local -a sync_pids=("$!")
    stop_wandb_uploads() {
        local pid
        for pid in "${sync_pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
        for pid in "${sync_pids[@]}"; do wait "$pid" || true; done
    }
    trap stop_wandb_uploads EXIT

    # An empty override disables the optional mirror. Only the uploader reads its credentials.
    local mirror="${VERL_WANDB_MIRROR_CONFIG-${VERL_DIR:-$PWD}/../../wandb_local/mirror.json}"
    if [[ -n "$mirror" && -f "$mirror" ]]; then
        python3 -u -m scripts.hope.wandb_live_sync --mirror-config "$mirror" --follow-experiment "$LOG_DIR" \
            >> "$LOG_DIR/wandb_mirror.log" 2>&1 &
        sync_pids+=("$!")
    elif [[ -n ${VERL_WANDB_MIRROR_CONFIG:-} ]]; then
        echo "W&B mirror config missing: $mirror" >&2
    fi
    "$@"
)
if [ "$MULTI_NODE" = "1" ]; then
    # ===== 多机：手动起 Ray 集群 =====
    # Pod names and Ray IPs do not identify the physical site. Advertise one
    # schedulable resource per host, including on the head (which may run rollout).
    ray_host=unknown
    if [[ ${K8S_NODE_NAME:-} =~ ^[[:alnum:]]+-[[:alnum:].-]+$ ]]; then
        ray_host=$K8S_NODE_NAME
    else
        echo "[actor_placement] Cannot identify physical site from K8S_NODE_NAME on rank $node_rank" >&2
    fi
    ray_host_resource=$(printf '{"verl_host:%s":1}' "$ray_host")

    ray_head_ready="$LOG_DIR/ray_head_ready"
    ray_head_done="$LOG_DIR/ray_head_done"
    stop_ray_node() {
        if [[ $node_rank == 0 ]]; then
            touch "$ray_head_done"
            # A launcher without an AFO job ID can reuse the same head address.
            if [[ -z ${AFO_APPID:-} ]]; then
                rm -f "$STAMP_FILE"
            fi
        fi
        if declare -F stop_gpu_sampler >/dev/null; then
            stop_gpu_sampler
        fi
        ray stop || true
    }
    if [ "$node_rank" = "0" ]; then
        trap stop_ray_node EXIT
        num_gpus=$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader | wc -l)
        # 主节点启动
        ray start --head --resources="$ray_host_resource" \
            --num-gpus=$num_gpus \
            --node-ip-address=$head_hostname \
            --port=$port \
            --disable-usage-stats

        echo "Ray head node started"
        touch "$ray_head_ready"
        if [[ "$defer_comm_preflight" == 1 ]]; then
            run_comm_preflight || echo "[comm_preflight] could not archive diagnostics"
        fi
        echo "time: $(date)"

        echo "Checking Ray status..."
        sleep 5
        ray status || true

        # 等待 Ray 集群所有 GPU 就绪
        sleep 10
        NGPUS_PER_NODE=8
        target_gpus=$((NNODES * NGPUS_PER_NODE))
        for i in $(seq 1 60); do
            n=$(python3 -c "import ray;ray.init(address='auto',ignore_reinit_error=True,logging_level='ERROR');print(int(ray.available_resources().get('GPU',0)))" 2>/dev/null || echo 0)
            echo "waiting GPUs: $n/${target_gpus}"
            [ "$n" -ge "$target_gpus" ] && break
            sleep 5
        done

        if (( n < target_gpus )); then
            echo "Ray did not register $target_gpus GPUs" >&2
            exit 1
        fi

        # ray job submit CLI 不支持 --exclude（只有 --runtime-env / --runtime-env-json）。
        # 排除大目录靠两点：根目录 .rayignore（Ray 打包时无条件读取）+ runtime_env.yaml 的 excludes。
        # Stream Ray Jobs output to the head log and propagate the driver's exit status.
        with_wandb_sync ray job submit --address="${master_addr}" \
            --working-dir "${VERL_DIR}" \
            --runtime-env "${RUNTIME_ENV}" \
            -- "${TRAIN_ARGS[@]}" 2>&1 | tee -a "$LOG_FILE"

        echo "FINISH"
    else
        # 工作节点连接到主节点
        for i in $(seq 1 60); do
            [[ -f "$ray_head_done" ]] && exit 1
            [[ -f "$ray_head_ready" ]] && break
            sleep 5
        done
        if [[ ! -f "$ray_head_ready" ]]; then
            echo "Ray head did not become ready" >&2
            exit 1
        fi
        num_gpus=$(nvidia-smi --query-gpu=gpu_name --format=csv,noheader | wc -l)
        ray start --address="${master_addr}" --num-gpus=$num_gpus --resources="$ray_host_resource"
        echo "Ray worker node started: $(date)"
        trap stop_ray_node EXIT
        while [[ ! -f "$ray_head_done" ]]; do
            sleep 5
        done
    fi
else
    # ===== 单机：由选定的 Python 入口调用 ray.init() =====
    # 先清理可能残留的 ray 进程，避免端口冲突
    ray stop -f 2>/dev/null || true
    pkill -9 -f 'raylet' 2>/dev/null || true
    pkill -9 -f 'ray::' 2>/dev/null || true
    pkill -9 -f 'gcs_server' 2>/dev/null || true
    rm -rf /tmp/ray/session_* 2>/dev/null || true
    # 不要让 ray.init() 误连到外部集群
    unset RAY_ADDRESS
    echo "Single-node mode, running training directly... $(date)"
    # 单机下 ray session 日志在 /tmp/ray/session_latest/logs/ 直接可看；
    # driver stdout 行缓冲落盘 driver.log，训练中可 tail -f。
    PYTHONUNBUFFERED=1 with_wandb_sync stdbuf -oL -eL "${TRAIN_ARGS[@]}" >> "${LOG_FILE}" 2>&1
    echo "DONE"
fi
