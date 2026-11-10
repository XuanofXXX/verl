#!/usr/bin/env bash
# Isolated, four-GPU integration check; never stops other Ray instances.
# CUDA_VISIBLE_DEVICES must name four idle GPUs on this host.
set -euo pipefail
VERL_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export VERL_DIR
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export PYTHONPATH="${VERL_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to four idle GPUs}"
IFS=, read -r -a SMOKE_GPU_IDS <<< "${CUDA_VISIBLE_DEVICES}"
if (( ${#SMOKE_GPU_IDS[@]} != 4 )); then
    echo "This check needs exactly four entries in CUDA_VISIBLE_DEVICES" >&2
    exit 1
fi
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_CUMEM_HOST_ENABLE=0
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export HYDRA_FULL_ERROR=1
export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
export VERL_ISOLATE_TRITON_CACHE=1
export RAY_TMPDIR=${RAY_TMPDIR:-"/tmp/ling3-ray-${UID}-$$"}
export RAY_ADDRESS=local
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
unset FLASHINFER_DISABLE_VERSION_CHECK NVTE_PROJECT_BUILDING
cd "${VERL_DIR}"
exec .venv/bin/python -m verl.trainer.main_ppo --config-name ppo_megatron_trainer \
    "actor_rollout_ref.model.path=${VERL_DIR}/models/inclusionAI/Ling-3.0-tiny" \
    actor_rollout_ref.model.trust_remote_code=true \
    actor_rollout_ref.model.use_remove_padding=true \
    "data.train_files=${VERL_DIR}/data/dapo_filter/dapo-17k_filtered_no8of8.parquet" \
    "data.val_files=${VERL_DIR}/data/dapo_filter/dapo-17k_filtered_no8of8.parquet" \
    data.val_max_samples=2 data.train_max_samples=16 data.train_batch_size=4 \
    data.max_prompt_length=256 data.max_response_length=64 data.truncation=left \
    data.dataloader_num_workers=0 data.trust_remote_code=true \
    algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false algorithm.filter_groups.enable=false \
    actor_rollout_ref.actor.ppo_mini_batch_size=4 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_dynamic_bsz=true actor_rollout_ref.actor.ppo_max_token_len_per_gpu=640 \
    actor_rollout_ref.actor.use_kl_loss=false actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.use_precision_aware_optimizer=true \
    actor_rollout_ref.actor.optim.exp_avg_dtype=bf16 actor_rollout_ref.actor.optim.exp_avg_sq_dtype=bf16 \
    actor_rollout_ref.actor.use_torch_compile=false \
    actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.context_parallel_size=1 \
    actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1 \
    actor_rollout_ref.actor.megatron.expert_model_parallel_size=2 \
    actor_rollout_ref.actor.megatron.expert_tensor_parallel_size=1 \
    actor_rollout_ref.actor.megatron.sequence_parallel=false \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform \
    actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1 \
    +actor_rollout_ref.actor.megatron.override_transformer_config.moe_router_fusion=false \
    +actor_rollout_ref.actor.megatron.override_transformer_config.gradient_accumulation_fusion=false \
    actor_rollout_ref.hybrid_engine=false \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.nnodes=1 actor_rollout_ref.rollout.n_gpus_per_node=2 \
    actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
    actor_rollout_ref.rollout.enforce_eager=true actor_rollout_ref.rollout.calculate_log_probs=true \
    actor_rollout_ref.rollout.n=2 actor_rollout_ref.rollout.max_num_seqs=4 \
    actor_rollout_ref.rollout.max_num_batched_tokens=640 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.checkpoint_engine.backend=nccl \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=256 \
    actor_rollout_ref.rollout.agent.num_workers=2 \
    trainer.use_v1=true trainer.v1.trainer_mode=separate_async \
    trainer.v1.separate_async.parameter_sync_step=1 \
    trainer.v1.separate_async.hybrid_rollout.enable_switch=false \
    trainer.nnodes=1 trainer.n_gpus_per_node=2 trainer.total_training_steps=2 \
    trainer.val_before_train=false trainer.test_freq=-1 trainer.save_freq=-1 \
    trainer.resume_mode=disable 'trainer.logger=[console]' \
    trainer.project_name=ling3_local_smoke trainer.experiment_name=four_gpu \
    ray_kwargs.ray_init.num_cpus=32 +ray_kwargs.ray_init.num_gpus=4 \
    +ray_kwargs.ray_init.object_store_memory=1073741824 \
    +ray_kwargs.ray_init.address=local +ray_kwargs.ray_init.include_dashboard=false \
    "ray_kwargs.ray_init.runtime_env.py_executable=${VERL_DIR}/.venv/bin/python" \
    transfer_queue.backend.SimpleStorage.num_data_storage_units=2 \
    "$@"
