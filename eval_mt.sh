domain="all_v3p6"
think_mode="qwen3_no_think"
notice_to="xiachunxuan"
gpu_num="4"
worker_gpu_type="80"

# Support multiple model paths as arguments (space-separated), or use default
if [ $# -eq 0 ]; then
    model_paths=(
        "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/ms-swift-4.1.0/logs/20260623_gkd_b8_audit/v0-20260628-200555/checkpoint-187"
    )
else
    model_paths=("$@")
fi

cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/shichengshun/project/moe_analysis

for model_path in "${model_paths[@]}"; do
    # Strip trailing slash
    model_path="${model_path%/}"

    if [[ "$model_path" == *"huggingface.co"* ]]; then
        # Open-source HuggingFace model: extract org/model after huggingface.co/
        # e.g. .../huggingface.co/Qwen/Qwen3-32B -> model_name=Qwen--Qwen3-32B
        hf_suffix="${model_path#*huggingface.co/}"
        model_name="${hf_suffix//\//__}"
        output_dir=${OUTPUT_DIR:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/ms-swift-4.1.0/logs/hf_eval/${model_name}"}
    else
        # Auto-extract model_name: the directory two levels above model_path
        # e.g. .../logs/20260623_gkd_b8_audit/v0-xxxx/checkpoint-187 -> 20260623_gkd_b8_audit
        model_name=$(basename "$(dirname "$(dirname "$model_path")")")

        # Auto-extract output_dir: go up two levels (strip vXXX/checkpoint-XXX) and append /eval
        # e.g. .../logs/20260623_gkd_b8_audit/v0-xxxx/checkpoint-187 -> .../logs/20260623_gkd_b8_audit/eval
        output_dir=${OUTPUT_DIR:-"$(dirname "$(dirname "$model_path")")/eval"}
    fi
    eval_task_name="$model_name"

    mkdir -p "$output_dir"

    echo "MODEL PATH:  $model_path"
    echo "MODEL NAME:  $model_name"
    echo "OUTPUT DIR:  $output_dir"

    python3 hope_eval.py  \
        --eval_task_name "${eval_task_name}" \
        --model_name "${model_name}" \
        --model_path "${model_path}" \
        --domain ${domain} \
        --think_mode ${think_mode} \
        --gpu_num  ${gpu_num}  \
        --output_dir ${output_dir}  \
        --workers_num 1 \
        --worker_gpu_type ${worker_gpu_type} \
        --worker_memory 640000 \
        --worker_vcore 32 \
        --worker_gpu_num ${gpu_num} \
        --notice_to ${notice_to}

done
