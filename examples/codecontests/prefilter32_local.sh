#!/usr/bin/env bash
set -euo pipefail
VERL_DIR=${VERL_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)}
export VERL_DIR
cd "$VERL_DIR"
export PREFILTER_SOURCE=${PREFILTER_SOURCE:-"$VERL_DIR/data/codecontests/checkers_multiturn"}
export PREFILTER_OUTPUT=${PREFILTER_OUTPUT:-"$VERL_DIR/data/codecontests/checkers_multiturn_roll32"}
export PREFILTER_SPLITS=${PREFILTER_SPLITS:-train}
: "${MODEL_PATH:?Set MODEL_PATH to a local model directory}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to idle local GPUs}"
export CUDA_VISIBLE_DEVICES
mkdir -p "$PREFILTER_OUTPUT"
exec > >(tee -a "$PREFILTER_OUTPUT/log_rank0.log") 2>&1
source .venv/bin/activate
export PYTHONPATH="$VERL_DIR:${PYTHONPATH:-}"
for library in "$VERL_DIR"/.venv/lib/python3.12/site-packages/nvidia/*/lib; do
    export LD_LIBRARY_PATH="$library:$LD_LIBRARY_PATH"
done
export CODECONTESTS_TESTLIB=${CODECONTESTS_TESTLIB:-"$VERL_DIR/data/codecontestsplus_runtime/testlib.h"}
export TOKENIZERS_PARALLELISM=false
export NCCL_CUMEM_HOST_ENABLE=0
export VLLM_MSGPACK_ZERO_COPY_THRESHOLD=999999999
export HYDRA_FULL_ERROR=1
export no_proxy="${no_proxy:-},127.0.0.1,localhost,::1"
export NO_PROXY="${NO_PROXY:-},127.0.0.1,localhost,::1"
command -v python
python -c 'import sys; print(sys.executable)'
command -v g++
test -f "$CODECONTESTS_TESTLIB"
python -u -m examples.codecontests.prefilter \
    "actor_rollout_ref.model.path=$MODEL_PATH" \
    actor_rollout_ref.rollout.nnodes=1 \
    actor_rollout_ref.rollout.n_gpus_per_node=2 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.load_format=auto \
    actor_rollout_ref.rollout.n=32 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
    actor_rollout_ref.rollout.max_num_seqs=64 \
    actor_rollout_ref.rollout.calculate_log_probs=false \
    actor_rollout_ref.rollout.agent.num_workers=8 \
    actor_rollout_ref.rollout.enable_rollout_routing_replay=false \
    data.max_prompt_length=8192 data.max_response_length=20480 \
    trainer.nnodes=1 trainer.n_gpus_per_node=2 "$@"
