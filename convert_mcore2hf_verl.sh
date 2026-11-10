env_path='/usr'
export PATH="${env_path}/bin:$PATH"
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}
export CUDNN_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn
export CPLUS_INCLUDE_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn/include

export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
export LIBRARY_PATH=$CUDA_HOME/lib64:$LIBRARY_PATH
export CPATH=$CUDA_HOME/include:$CPATH

set -euo pipefail

# Reference HF model — source of config.json + tokenizer when the verl
# checkpoint does not already carry them (verl leaves model/huggingface empty).
HF_BASE=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507

# --- Normalize CKPT_DIR -------------------------------------------------------
# Input may point at any level of the saved checkpoint tree:
#   .../global_step_320
#   .../global_step_320/actor
#   .../global_step_320/actor/model
#   .../global_step_320/actor/model/dist_ckpt
# Normalize all of them to the canonical dist_ckpt directory.
CKPT_DIR=${1:-}
if [ -z "$CKPT_DIR" ]; then
    echo "Usage: $0 <ckpt_dir>  (basename: global_step_* | actor | model | dist_ckpt)" >&2
    exit 1
fi
CKPT_DIR="${CKPT_DIR%/}"  # strip trailing slash

case "$(basename "$CKPT_DIR")" in
    dist_ckpt)     : ;;                                       # already canonical
    model)         CKPT_DIR="$CKPT_DIR/dist_ckpt" ;;
    actor)         CKPT_DIR="$CKPT_DIR/model/dist_ckpt" ;;
    global_step_*) CKPT_DIR="$CKPT_DIR/actor/model/dist_ckpt" ;;
    *)
        echo "Error: unrecognized ckpt dir basename '$(basename "$CKPT_DIR")'" >&2
        echo "Expected one of: global_step_*, actor, model, dist_ckpt" >&2
        exit 1 ;;
esac

if [ ! -d "$CKPT_DIR" ]; then
    echo "Error: dist_ckpt directory not found: $CKPT_DIR" >&2
    exit 1
fi

# dist_ckpt -> ../..  is the actor dir;  sibling 'huggingface' is the HF output.
MODEL_DIR=$(dirname "$CKPT_DIR")          # .../global_step_XXX/actor/model
ACTOR_DIR=$(dirname "$MODEL_DIR")         # .../global_step_XXX/actor
OUTPUT_DIR="$MODEL_DIR/huggingface"       # .../global_step_XXX/actor/model/huggingface

echo "CKPT_DIR   (mcore dist_ckpt): $CKPT_DIR" # global_step_xxx/actor/model/dist_ckpt
echo "ACTOR_DIR  (merger local_dir): $ACTOR_DIR"
echo "OUTPUT_DIR (hf target)       : $OUTPUT_DIR"

# --- Seed config + tokenizer into OUTPUT_DIR ----------------------------------
# verl's MegatronModelMerger reads HF config/tokenizer from <local_dir>/model/huggingface
# (= OUTPUT_DIR). The checkpoint leaves that dir empty, so seed it from HF_BASE.
mkdir -p "$OUTPUT_DIR"
if [ ! -f "$OUTPUT_DIR/config.json" ] || [ ! -f "$OUTPUT_DIR/tokenizer.json" ]; then
    echo "Seeding config + tokenizer from HF_BASE -> $OUTPUT_DIR"
    for f in config.json generation_config.json tokenizer.json tokenizer_config.json vocab.json merges.txt; do
        [ -f "$HF_BASE/$f" ] && cp -n "$HF_BASE/$f" "$OUTPUT_DIR/"
    done
fi

cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl

source .venv/bin/activate
cp "$HF_BASE"/{config.json,generation_config.json,tokenizer.json,tokenizer_config.json,vocab.json,merges.txt}  "$ACTOR_DIR/model/huggingface/"
# Merge Megatron dist_ckpt back to HuggingFace format. Output (weights + config
# + tokenizer) is written to OUTPUT_DIR. Add --use_cpu_initialization for models
# that do not fit on a single GPU.

NUM_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)


torchrun --nproc_per_node $NUM_GPUS -m verl.model_merger merge \
    --backend megatron \
    --local_dir "$ACTOR_DIR" \
    --target_dir "$OUTPUT_DIR"
