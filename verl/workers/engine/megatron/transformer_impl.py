# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import inspect
import logging
import os
from contextlib import nullcontext
from functools import partial
from typing import Any, Callable, ContextManager, Iterator

import torch
import torch.distributed
from megatron.core import parallel_state as mpu
from megatron.core.package_info import __version__
from megatron.core.pipeline_parallel import get_forward_backward_func
from omegaconf import OmegaConf
from tensordict import TensorDict

import verl.utils.torch_functional as verl_F
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.megatron_checkpoint_manager import MegatronCheckpointManager
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.debug import log_gpu_memory_usage
from verl.utils.device import get_device_id, get_device_name, get_torch_device
from verl.utils.dynamic_cp_scheduler import (
    DCP_GROUP_LEADER,
    DCP_LOCAL_NUM_TOKENS,
    DCP_PADDING_MASK,
    DCP_SAMPLE_IDS,
    DynamicCPScheduler,
    get_megatron_dynamic_cp_scheduler_cls,
    postprocess_dynamic_cp_batch,
)
from verl.utils.megatron.hidden_state_metrics import HiddenStateMetricsCollector
from verl.utils.megatron.parameter_metrics import ParameterMetricsCollector, megatron_unique_parameter
from verl.utils.megatron.pipeline_parallel import make_batch_generator
from verl.utils.megatron.router_replay_patch import (
    RouterReplay,
    RouterReplayAction,
    apply_router_replay_patch,
    compute_routing_reweight,
    compute_rspo_weights,
)
from verl.utils.megatron.router_replay_utils import (
    RouterReplayHelper,
    align_r3_router_replay_data,
    build_r3_replay_mask,
    format_drift_metrics,
    gather_and_clear_drift_stats,
    is_moe_layer,
    iter_model_routers,
    margin_replay_options,
    merge_nested_router_maps,
    merge_router_topk_indices,
    merge_router_topk_probs,
    pp_gather,
    reorder_and_merge_vpp_layers,
    restore_router_token_values,
    set_model_router_replay_action,
    set_router_replay_data,
    split_routing_reference,
)
from verl.utils.megatron.tensor_parallel import (
    vocab_parallel_entropy,
    vocab_parallel_entropy_with_chunking,
    vocab_parallel_log_probs_from_logits,
    vocab_parallel_sum_pi_squared,
)
from verl.utils.megatron_peft_utils import build_peft_config_for_vllm
from verl.utils.megatron_utils import (
    check_mtp_config,
    get_megatron_module_device,
    get_megatron_mtp_loss,
    load_megatron_model_to_gpu,
    load_megatron_optimizer,
    offload_megatron_model_to_cpu,
    offload_megatron_optimizer,
    patch_engine_mtp,
    register_megatron_training_hooks,
    unwrap_model,
)
from verl.utils.metric import AggregationType, Metric
from verl.utils.model import extract_multi_modal_inputs, load_mcore_dist_weights
from verl.utils.seqlen_balancing import restore_dynamic_batch
from verl.workers.config import HFModelConfig, McoreEngineConfig, McoreOptimizerConfig
from verl.workers.utils.padding import response_from_nested

from ..base import BaseEngine, BaseEngineCtx, EngineRegistry
from ..utils import detach_tree, postprocess_batch_func, prepare_micro_batches
from .utils import set_random_seed

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@torch.no_grad()
def _router_shift_metrics(signals, mask):
    """Export all response-masked summaries in one transfer per microbatch."""
    if not mask.numel():
        return {}
    count = mask.sum()
    rows = []
    for delta, gamma in signals.values():
        rows.append(
            torch.stack(
                (
                    delta.masked_fill(~mask, 0).sum(),
                    delta.masked_fill(~mask, -torch.inf).amax(),
                    gamma.masked_fill(~mask, 0).sum(),
                    gamma.masked_fill(~mask, torch.inf).amin(),
                )
            )
        )
    count, *values = torch.cat((count.reshape(1), torch.stack(rows).flatten())).cpu().tolist()
    if not count:
        return {}
    metrics = {}
    for i, name in enumerate(signals):
        delta_sum, delta_max, gamma_sum, gamma_min = values[4 * i : 4 * i + 4]
        prefix = f"stability/router_drift_{name}"
        metrics[f"{prefix}/delta_mean"] = Metric(value=delta_sum / count, aggregation=AggregationType.MEAN)
        metrics[f"{prefix}/gamma_mean"] = Metric(value=gamma_sum / count, aggregation=AggregationType.MEAN)
        # Preserve max/min across microbatches in the trainer's metric reducer.
        metrics[f"{prefix}/delta_max"] = [delta_max]
        metrics[f"{prefix}/gamma_min"] = [gamma_min]
    return metrics


def _resolve_fused_temperature(temperature: float | torch.Tensor) -> float:
    """Return the scalar temperature required by fused linear cross entropy."""
    values = torch.as_tensor(temperature).detach().flatten()
    if values.numel() == 0 or not torch.isfinite(values).all().item():
        raise ValueError("temperature must contain finite values")
    if not torch.all(values == values[0]).item():
        raise NotImplementedError(
            "Megatron fused kernels require a uniform temperature; set use_fused_kernels=False "
            "for per-sample temperatures."
        )
    return max(float(values[0].item()), 1e-8)


def _validate_dcp_world_size(dpcp_size: int) -> None:
    """Validate the topology accepted by Megatron-Core's dynamic group builder."""
    if dpcp_size < 2 or dpcp_size % 2 != 0:
        raise ValueError(
            f"Dynamic CP requires the DPxCP world size to be an even integer of at least two, got DPxCP={dpcp_size}."
        )


def _check_dcp_unsupported_features(engine_config, model_config, tf_config=None, batch=None) -> None:
    """Validate DCP capabilities as model, transformer, and batch state become available."""
    if not engine_config.dynamic_context_parallel:
        return
    if not engine_config.use_remove_padding:
        raise ValueError("dynamic_context_parallel requires use_remove_padding=True")
    if engine_config.pad_to_length:
        raise NotImplementedError("dynamic_context_parallel does not support pad_to_length")
    if model_config.model_type == "value_model":
        raise NotImplementedError("Dynamic CP currently supports language models only")
    if hasattr(model_config.hf_config, "vision_config"):
        raise NotImplementedError("Dynamic CP does not support multimodal models")
    if engine_config.virtual_pipeline_model_parallel_size not in (None, 1):
        raise NotImplementedError("Dynamic CP does not support virtual pipeline parallelism")

    if tf_config is not None:
        if getattr(tf_config, "fp8", None) not in (None, False):
            raise NotImplementedError("Dynamic CP does not support FP8 training")
        needs_replay = engine_config.router_replay.mode != "disabled" or getattr(
            engine_config.router_replay, "logprob_decomposition_interval", 0
        )
        if needs_replay and getattr(tf_config, "moe_router_fusion", False):
            raise NotImplementedError("Dynamic CP router replay requires moe_router_fusion=False")

    if batch is not None:
        if tu.get_non_tensor_data(batch, key="distillation_use_topk", default=False) or tu.get_non_tensor_data(
            batch, key="distillation_only", default=False
        ):
            raise NotImplementedError("Dynamic CP does not support distillation")


def _attach_dcp_recorded_routes(
    losses_reduced: list[dict], layers_topk_idx: torch.Tensor, output_key: str = "routed_experts"
) -> None:
    """Attach recorded routes to DCP micro-batches without dropping or inventing samples."""
    recorded_routes = list(layers_topk_idx.unbind())
    cursor = 0
    for micro_batch_index, micro_output in enumerate(losses_reduced):
        micro_sample_ids = micro_output.get(DCP_SAMPLE_IDS)
        if not micro_sample_ids:
            raise RuntimeError(f"DCP router replay micro-batch {micro_batch_index} has no sample ids")
        end = cursor + len(micro_sample_ids)
        if end > len(recorded_routes):
            raise RuntimeError(
                "DCP router replay produced fewer route tensors than scheduled samples: "
                f"need {end}, got {len(recorded_routes)}"
            )
        micro_output.setdefault("model_output", {})[output_key] = torch.nested.as_nested_tensor(
            recorded_routes[cursor:end], layout=torch.jagged
        )
        cursor = end

    if cursor != len(recorded_routes):
        raise RuntimeError(
            f"DCP router replay produced unconsumed route tensors: consumed {cursor}, recorded {len(recorded_routes)}"
        )


class MegatronEngine(BaseEngine):
    # mcore keeps model-parallel-local params resident and moves large host
    # buffers every step; pinning the whole delta snapshot set on top of that
    # starves the node's cudaHostAlloc pool and surfaces as CUDA OOM in
    # unrelated allocations (observed at 30B/235B) -- pageable is the safe
    # default here.
    delta_pin_snapshots = False

    @staticmethod
    def _get_context_parallel_layout(unwrapped_model) -> str:
        if getattr(unwrapped_model.config, "experimental_attention_variant", None) == "dsv4_hybrid":
            return "contiguous"
        return "zigzag"

    def __init__(
        self,
        model_config: HFModelConfig,
        engine_config: McoreEngineConfig,
        optimizer_config: McoreOptimizerConfig,
        checkpoint_config: CheckpointConfig,
    ):
        super().__init__()

        self.model_config = model_config
        self.engine_config = engine_config
        self.optimizer_config = optimizer_config
        self.checkpoint_config = checkpoint_config
        assert self.engine_config.use_mbridge, "use_mbridge must be True"
        _check_dcp_unsupported_features(self.engine_config, self.model_config)
        self._init_device_mesh()

        set_random_seed(seed=self.engine_config.seed)

        self._is_offload_param = self.engine_config.param_offload
        self._is_offload_optimizer = self.engine_config.optimizer_offload

        self.mode = None

        self._hf_export_tasks = None

        # QAT configuration
        self._qat_config = getattr(self.engine_config, "qat", None)
        self._qat_enabled = self._qat_config is not None and getattr(self._qat_config, "enable", False)
        if self._qat_enabled:
            logger.info(f"QAT enabled in MegatronEngine: mode={self._qat_config.mode}")

        # Router replay configuration for MoE models
        self.enable_routing_replay = self.engine_config.router_replay.mode != "disabled"
        self.enable_diagnostic_replay = (
            not self.enable_routing_replay and self.engine_config.router_replay.logprob_decomposition_interval > 0
        )
        self.enable_regret_is = self.engine_config.router_replay.regret_is_enabled
        self.enable_rspo = self.engine_config.router_replay.rspo_enabled
        self.routing_reweight = self.engine_config.router_replay.routing_reweight
        self.enable_routing_reweight = self.routing_reweight.active
        if self.enable_regret_is and self.engine_config.router_replay.mode == "R2":
            raise ValueError(
                "router_replay.regret_is_enabled is incompatible with router_replay.mode='R2'. "
                "Use mode='disabled' for observe-only native routing, or mode='R3' to replay rollout routes."
            )
        # Token dropout is the hard-threshold counterpart of REIS: it shares
        # the same per-token signal collection and PP transport, so the
        # config-level mutual exclusion is the only guard needed here.
        self.enable_token_dropout = self.engine_config.router_replay.token_dropout_enabled
        # Logging-only router drift between π_new (actor update) and π_old
        # (frozen compute_log_prob pass) on the old activated experts. Reuses
        # RSPO's Eq. (5) signal without touching the loss.
        self.enable_pinew_piold_drift = self.engine_config.router_replay.pinew_piold_drift_enabled
        # Total MoE layer count of the full model (not the PP-local chunk),
        # used to normalize the summed per-layer mismatch count into a ratio.
        # Computed lazily because ``self.tf_config`` is finalized by
        # ``make_megatron_module`` after ``__init__``.
        self._num_moe_layers: int | None = None
        if self.enable_token_dropout and self.engine_config.router_replay.mode == "R2":
            raise ValueError(
                "router_replay.token_dropout_enabled is incompatible with router_replay.mode='R2'. "
                "Use mode='disabled' for observe-only native routing, or mode='R3' to replay rollout routes."
            )
        # Disabled mode obtains rollout routes only for comparison; the actor
        # still follows native routing during its forward and backward pass.
        self.enable_routing_observation = self.engine_config.router_replay.mode == "disabled" and (
            self.engine_config.router_replay.drift_metric
            or self.enable_rspo
            or self.enable_regret_is
            or self.enable_token_dropout
            or self.enable_pinew_piold_drift
            or self.enable_routing_reweight
        )
        # PP regret transport is per ``forward_backward_batch`` invocation.
        # It is initialized immediately before invoking Megatron's schedule.
        # The transport is an asymmetric isend/recv on Megatron's tp-pp group
        # (``mpu.get_model_parallel_group()``) — see
        # ``_exchange_pipeline_token_regret`` for why this is the only safe
        # exchange point and why no ad-hoc process group may be used.
        self._pipeline_regret_send_works: list[object] = []
        self._pipeline_regret_send_tensors: list[torch.Tensor] = []
        self._pipeline_regret_last_stage_queue: list[torch.Tensor] = []
        # True only while the forward-only old-logprob pass captures the
        # π_old native top-k for the policy-drift baseline.
        self._native_baseline_active = False
        if (
            self.enable_rspo or self.enable_regret_is or self.enable_token_dropout or self.enable_pinew_piold_drift
        ) and torch.distributed.is_initialized():
            self._warm_up_regret_transport()
        logger.info(f"enable_routing_replay in MegatronEngine: {self.enable_routing_replay}")
        if self.enable_routing_replay or self.enable_routing_observation or self.enable_diagnostic_replay:
            apply_router_replay_patch()
            self.mini_layer_topk_idx_list = []
            self.mini_layer_topk_prob_list = []
        # Apply checkpoint patch for MoE models
        from verl.utils.device import is_cuda_available, is_npu_available

        if is_npu_available and __version__ >= "0.16.0":
            from verl.models.mcore.patch import apply_mtp_inference_patch

            apply_mtp_inference_patch()

        if is_cuda_available:
            from verl.models.mcore.patch import apply_patch_megatron_recomputation_backward

            apply_patch_megatron_recomputation_backward()

    def _init_device_mesh(self):
        # TODO: set different parallelism for actor, critic, ref
        if self.engine_config.dynamic_context_parallel:
            get_megatron_dynamic_cp_scheduler_cls()

        if mpu.is_initialized():
            if self.engine_config.dynamic_context_parallel:
                dpcp_size = mpu.get_data_parallel_world_size(with_context_parallel=True)
                _validate_dcp_world_size(dpcp_size)
                try:
                    mpu.get_dynamic_data_context_parallel_groups(group_size=1)
                except (KeyError, AssertionError, AttributeError) as exc:
                    raise RuntimeError(
                        "Dynamic CP is enabled on this engine, but Megatron model-parallel state was already "
                        "initialized without dynamic DPxCP groups. Enable dynamic_context_parallel consistently "
                        "on every colocated Megatron engine (for example the reference model)."
                    ) from exc
            return

        extra_args = dict()

        if self.engine_config.dynamic_context_parallel:
            assert "dynamic_context_parallel" in inspect.signature(mpu.initialize_model_parallel).parameters, (
                "dynamic_context_parallel is not supported in your megatron version, "
                + "please update your megatron version to the latest version"
            )
            dpcp_size = torch.distributed.get_world_size() // (
                self.engine_config.tensor_model_parallel_size * self.engine_config.pipeline_model_parallel_size
            )
            _validate_dcp_world_size(dpcp_size)
            extra_args["dynamic_context_parallel"] = self.engine_config.dynamic_context_parallel

        mpu.initialize_model_parallel(
            tensor_model_parallel_size=self.engine_config.tensor_model_parallel_size,
            pipeline_model_parallel_size=self.engine_config.pipeline_model_parallel_size,
            virtual_pipeline_model_parallel_size=self.engine_config.virtual_pipeline_model_parallel_size,
            use_sharp=False,
            context_parallel_size=self.engine_config.context_parallel_size,
            expert_model_parallel_size=self.engine_config.expert_model_parallel_size,
            expert_tensor_parallel_size=self.engine_config.expert_tensor_parallel_size,
            nccl_communicator_config_path=None,
            **extra_args,
        )

    def _build_tf_config(self):
        from verl.utils.megatron_utils import mapping_string_to_attn_backend
        from verl.utils.torch_dtypes import PrecisionType

        self.is_value_model = self.model_config.model_type == "value_model"
        self.share_embeddings_and_output_weights = self.model_config.share_embeddings_and_output_weights

        check_mtp_config(self.model_config, self.engine_config)

        self.param_dtype = PrecisionType.to_dtype(self.engine_config.dtype)
        self.dtype = PrecisionType.to_dtype(self.param_dtype)

        override_transformer_config = mapping_string_to_attn_backend({**self.engine_config.override_transformer_config})
        if self.is_value_model:
            # A value head cannot share weights with the vocabulary embedding. Force the HF
            # flag off and record it for the checkpoint manager. Apply the
            # override to the provider after it is created.
            self.model_config.hf_config.tie_word_embeddings = False
            self.share_embeddings_and_output_weights = False
        if self.engine_config.dynamic_context_parallel:
            override_transformer_config.update(
                {
                    "calculate_per_token_loss": True,
                    "context_parallel_size": self.engine_config.context_parallel_size,
                    # verl invokes the MCore scheduler before the pipeline schedule.
                    "dynamic_context_parallel": False,
                    "max_seqlen_per_dp_cp_rank": self.engine_config.max_seqlen_per_dp_cp_rank,
                }
            )
        if getattr(self.model_config.hf_config, "model_type", None) == "deepseek_v4" and (
            self.engine_config.context_parallel_size > 1 or self.engine_config.dynamic_context_parallel
        ):
            override_transformer_config.update(
                {
                    "cp_partition_mode": "contiguous",
                    "sequence_packing_scheduler": "default_dynamic_cp",
                }
            )
        self.provider = None
        from verl.models.mcore.bridge import AutoBridge

        # Use Megatron-Bridge to convert HF config to Megatron config
        bridge = AutoBridge.from_hf_pretrained(
            self.model_config.local_path, trust_remote_code=self.model_config.trust_remote_code
        )
        # Get Megatron provider and configure it
        provider = bridge.to_megatron_provider(load_weights=False)

        # Match verl implementation (need variable_seq_lengths)
        from megatron.core.transformer.enums import AttnBackend

        virtual_pipeline_model_parallel_size = self.engine_config.virtual_pipeline_model_parallel_size
        provider_overrides = {
            "tensor_model_parallel_size": self.engine_config.tensor_model_parallel_size,
            "pipeline_model_parallel_size": self.engine_config.pipeline_model_parallel_size,
            "expert_model_parallel_size": self.engine_config.expert_model_parallel_size,
            "expert_tensor_parallel_size": self.engine_config.expert_tensor_parallel_size,
            "virtual_pipeline_model_parallel_size": virtual_pipeline_model_parallel_size,
            "context_parallel_size": self.engine_config.context_parallel_size,
            "sequence_parallel": self.engine_config.sequence_parallel,
            "overlap_p2p_comm": (
                virtual_pipeline_model_parallel_size is not None and virtual_pipeline_model_parallel_size > 1
            ),
            "batch_p2p_comm": False,
            "variable_seq_lengths": True,
            "attention_backend": AttnBackend.flash,
            "moe_token_dispatcher_type": "alltoall",
            "moe_router_load_balancing_type": "none",
        }
        for key, value in override_transformer_config.items():
            provider_overrides[key] = value
        # Value head can't tie embeddings (see the value-model note above). Apply it on
        # the provider here rather than via override_transformer_config.
        if self.is_value_model and hasattr(provider, "share_embeddings_and_output_weights"):
            provider_overrides["share_embeddings_and_output_weights"] = False
        if (
            self.model_config.hf_config.model_type == "deepseek_v4"
            and not self.model_config.mtp.enable
            and getattr(provider, "mtp_num_layers", 0)
        ):
            provider_overrides["mtp_num_layers"] = 0
            csa_compress_ratios = getattr(provider, "csa_compress_ratios", None)
            if csa_compress_ratios is not None:
                provider_overrides["csa_compress_ratios"] = csa_compress_ratios[: provider.num_layers]
        if self.enable_routing_replay or self.enable_routing_observation or self.enable_diagnostic_replay:
            if hasattr(provider, "moe_enable_routing_replay"):
                provider_overrides["moe_enable_routing_replay"] = True
            else:
                provider_overrides["enable_routing_replay"] = True

        if self._qat_enabled:
            from megatron.bridge.models.gpt_provider import modelopt_transformer_layer_spec

            provider.transformer_layer_spec = modelopt_transformer_layer_spec

        # Megatron-Bridge >= v0.5.0 provides apply_overrides_and_finalize.
        # Megatron-Bridge <  v0.5.0 does not, so we fall back to manual setattr + finalize.
        if hasattr(provider, "apply_overrides_and_finalize"):
            provider.apply_overrides_and_finalize(
                dtype=self.param_dtype,
                overrides=provider_overrides,
            )
        else:
            provider.params_dtype = self.param_dtype
            provider.fp16 = self.param_dtype == torch.float16
            provider.bf16 = self.param_dtype == torch.bfloat16
            for name, value in provider_overrides.items():
                setattr(provider, name, value)
            if hasattr(provider, "finalize"):
                provider.finalize()
        self.provider = provider
        self.bridge = bridge

        self.tf_config = None  # Set after the provider creates the model.

        from verl.workers.config.megatron_peft import get_peft_cls

        self.peft_cls = get_peft_cls(
            model_config=self.model_config, bridge=self.bridge, provider=self.provider, dtype=self.param_dtype
        )

    def _resolve_override_ddp_config(self):
        """Keep the DDP grad-bucket dtype consistent with the optimizer's grad buffer.

        Default to FP32 gradient reduction for the conventional optimizer. When
        the precision-aware optimizer is opted into with a sub-FP32
        ``main_grads_dtype``, reduce gradients in that lower precision instead.
        An explicit ``override_ddp_config`` value always wins.

        For Muon + LayerWise, also enable ``use_layer_wise_param_layout`` on the
        DDP config so master weights live in the param buffer (not fp32 clones).
        """
        from verl.utils.megatron.optimizer import is_muon_layer_wise_config
        from verl.utils.torch_dtypes import PrecisionType

        override_ddp_config = dict(self.engine_config.override_ddp_config or {})
        opt_cfg = self.optimizer_config
        if opt_cfg is not None and "grad_reduce_in_fp32" not in override_ddp_config:
            use_low_precision_main_grads = (
                getattr(opt_cfg, "use_precision_aware_optimizer", False)
                and PrecisionType.to_dtype(getattr(opt_cfg, "main_grads_dtype", "fp32")) != torch.float32
            )
            override_ddp_config["grad_reduce_in_fp32"] = not use_low_precision_main_grads
        if opt_cfg is not None and is_muon_layer_wise_config(opt_cfg):
            override_ddp_config.setdefault("use_layer_wise_param_layout", True)
        return override_ddp_config

    def _build_megatron_module(self):
        from verl.utils.megatron.optimizer import is_muon_layer_wise_config
        from verl.utils.megatron_utils import McoreModuleWrapperConfig, make_megatron_module
        from verl.utils.model import print_model_size

        if self.engine_config.forward_only:
            wrap_with_ddp = False
        else:
            wrap_with_ddp = True

        layer_wise_muon = is_muon_layer_wise_config(self.optimizer_config)
        wrap_config = McoreModuleWrapperConfig(
            is_value_model=self.is_value_model,
            wrap_with_ddp=wrap_with_ddp,
            use_distributed_optimizer=self.engine_config.use_distributed_optimizer,
            use_layer_wise_distributed_optimizer=layer_wise_muon,
            use_megatron_fsdp=self.engine_config.use_megatron_fsdp,
        )
        override_ddp_config = self._resolve_override_ddp_config()

        module, updated_tf_config = make_megatron_module(
            wrap_config=wrap_config,
            hf_config=self.model_config.hf_config,
            bridge=self.bridge,
            provider=self.provider,
            override_model_config=self.engine_config.override_mcore_model_config,
            override_ddp_config=override_ddp_config,
            peft_cls=self.peft_cls,
            peft_config=self.model_config.get("lora", None),
        )
        self.tf_config = updated_tf_config
        if (
            os.getenv("VERL_DEEPEP_FUSED_MULTIHOT") == "1"
            and not self.engine_config.forward_only
            and not self.is_value_model
        ):
            from verl.utils.megatron.deepep_multihot import enable_fused_multihot

            count = enable_fused_multihot(module)
            print(f"[deepep_multihot] rank={torch.distributed.get_rank()} fused_managers={count}", flush=True)
        from verl.utils.megatron.router_layer_selection import resolve_rollout_layers

        self._rollout_layer_indices = resolve_rollout_layers(
            self.engine_config.router_replay.rollout_layers,
            self.engine_config.router_replay.naive_layers,
            self.model_config.hf_config,
            self.tf_config,
        )
        if self._rollout_layer_indices is not None:
            logger.info("Selective R3 global Megatron rollout positions: %s", sorted(self._rollout_layer_indices))
        if self.enable_diagnostic_replay and not self.enable_routing_observation:
            # Installing replay controllers must not replace the baseline top-k kernel during training.
            for _, router in iter_model_routers(module):
                router.native_when_idle = True
        has_moe = not self.routing_reweight.active or (
            bool(getattr(self.tf_config, "num_moe_experts", None))
            and any(is_moe_layer(self.tf_config, i) for i in range(self.tf_config.num_layers))
        )
        if not has_moe:
            self.enable_routing_reweight = False
            if self.routing_reweight.active:
                self.enable_routing_replay = False
            if not any(
                (
                    self.engine_config.router_replay.drift_metric,
                    self.enable_rspo,
                    self.enable_regret_is,
                    self.enable_token_dropout,
                    self.enable_pinew_piold_drift,
                )
            ):
                self.enable_routing_observation = False
        if self.enable_routing_reweight and torch.distributed.is_initialized():
            self._warm_up_regret_transport()
        print(f"module: {len(module)}")

        if self.engine_config.use_dist_checkpointing:
            load_mcore_dist_weights(
                module, self.engine_config.dist_checkpointing_path, is_value_model=self.is_value_model
            )
        else:
            # A VLM's value head lives inside language_model, while a text-only
            # model owns it directly. Both retain their freshly initialized head.
            allowed_mismatched_params = (
                ["output_layer.weight", "language_model.output_layer.weight"] if self.is_value_model else []
            )
            self.bridge.load_hf_weights(
                module, self.model_config.local_path, allowed_mismatched_params=allowed_mismatched_params
            )

        if torch.distributed.get_rank() == 0:
            print_model_size(module[0])

        if self.enable_routing_replay:
            print(f"routing replay layers: {len(RouterReplay.router_instances)}")

        return module

    def _maybe_enable_fused_kernels(self):
        if not self.engine_config.use_fused_kernels:
            return

        if not self.engine_config.use_remove_padding or self.is_value_model or self.model_config.mtp.enable:
            logger.warning_once(
                "Fused kernels require remove-padding and are not supported for value models or when MTP is enabled "
                "in Megatron engine; disabling."
            )
            self.engine_config.use_fused_kernels = False
            return

        from verl.models.mcore.model_forward_fused import patch_fused_forward

        for model in self.module:
            patch_fused_forward(model)

    def _build_optimizer(self):
        from verl.utils.megatron.optimizer import get_megatron_optimizer, init_megatron_optim_config

        optim_config_megatron = init_megatron_optim_config(
            self.optimizer_config,
            use_distributed_optimizer=self.engine_config.use_distributed_optimizer,
            fp16=self.param_dtype == torch.float16,
            bf16=self.param_dtype == torch.bfloat16,
        )
        optimizer = get_megatron_optimizer(model=self.module, config=optim_config_megatron)
        register_megatron_training_hooks(self.module, optimizer)
        return optimizer

    def _build_lr_scheduler(self):
        from verl.utils.megatron.optimizer import get_megatron_optimizer_param_scheduler

        optimizer_scheduler = get_megatron_optimizer_param_scheduler(
            optimizer=self.optimizer, config=self.optimizer_config
        )
        return optimizer_scheduler

    @property
    def is_param_offload_enabled(self) -> bool:
        return self._is_offload_param

    @property
    def is_optimizer_offload_enabled(self) -> bool:
        return self._is_offload_optimizer

    def is_mp_src_rank_with_outputs(self):
        return (
            mpu.get_tensor_model_parallel_rank() == 0
            and mpu.get_pipeline_model_parallel_rank() == mpu.get_pipeline_model_parallel_world_size() - 1
            and mpu.get_context_parallel_rank() == 0
            and (not self.engine_config.dynamic_context_parallel or mpu.get_data_parallel_rank() == 0)
        )

    def _should_retain_router_maps(self):
        return self.engine_config.dynamic_context_parallel or (
            mpu.get_context_parallel_rank() == 0 and mpu.get_tensor_model_parallel_rank() == 0
        )

    def initialize(self):
        self._hf_export_tasks = None
        self._build_tf_config()
        _check_dcp_unsupported_features(self.engine_config, self.model_config, tf_config=self.tf_config)

        self.module = self._build_megatron_module()

        if self._qat_enabled and not self.engine_config.forward_only:
            from verl.utils.modelopt import apply_qat_to_modules

            self.module = apply_qat_to_modules(self.module, self._qat_config)

        self._maybe_enable_fused_kernels()

        if self.model_config.mtp.enable:
            patch_engine_mtp(self.module, self.model_config)
        elif (
            self.engine_config.forward_only
            and self.engine_config.override_transformer_config.get("mtp_num_layers") == 0
        ):
            from verl.models.mcore.mtp_patch import patch_postprocess

            for model in self.module:
                patch_postprocess(model)

        # For forward_only, we don't need optimizer, lr_scheduler, checkpoint_mananager
        if self.engine_config.forward_only:
            self.optimizer = None
            self.lr_scheduler = None
            self.to(device="cpu", model=self._is_offload_param, optimizer=False, grad=False)
            log_gpu_memory_usage("After offload model during init (forward_only)", logger=logger)
            return

        self.optimizer = self._build_optimizer()
        self.lr_scheduler = self._build_lr_scheduler()

        full_reshardable = self.engine_config.dist_ckpt_optim_fully_reshardable
        mem_eff = self.engine_config.distrib_optim_fully_reshardable_mem_efficient

        tmp_config = OmegaConf.create(
            {
                "model": {"path": self.model_config.local_path},
                "megatron": {
                    "dist_ckpt_optim_fully_reshardable": full_reshardable,
                    "distrib_optim_fully_reshardable_mem_efficient": mem_eff,
                },
            }
        )

        role = "actor" if not self.is_value_model else "critic"

        self.checkpoint_mananager = MegatronCheckpointManager(
            config=tmp_config,
            checkpoint_config=self.checkpoint_config,
            model_config=self.model_config.hf_config,
            transformer_config=self.tf_config,
            role=role,
            model=self.module,
            arch=self.model_config.architectures[0],
            hf_config=self.model_config.hf_config,
            param_dtype=self.param_dtype,
            share_embeddings_and_output_weights=self.share_embeddings_and_output_weights,
            processing_class=self.model_config.get_processor(),
            optimizer=self.optimizer,
            optimizer_scheduler=self.lr_scheduler,
            use_distributed_optimizer=self.engine_config.use_distributed_optimizer,
            use_checkpoint_opt_param_scheduler=self.optimizer_config.use_checkpoint_opt_param_scheduler,
            use_dist_checkpointing=self.engine_config.use_dist_checkpointing,
            bridge=self.bridge,
            provider=self.provider,
            peft_cls=self.peft_cls,
            use_megatron_fsdp=self.engine_config.use_megatron_fsdp,
        )

        self.to(
            device="cpu",
            model=self._is_offload_param,
            optimizer=self._is_offload_optimizer,
            grad=self._is_offload_param,
        )

        log_gpu_memory_usage("After offload model/optimizer/grad during init", logger=logger)

    def train_mode(self, **kwargs):
        """
        Context manager entry for switching the engine and model into training mode.

        Usage:
            with engine.train_mode():
                # runs in training mode
        """
        return EngineTrainModeCtx(self, **kwargs)

    def eval_mode(self, **kwargs):
        """
        Context manager entry for switching the engine and model into evaluation mode.

        Usage:
            with engine.eval_mode():
                # runs in evaluation mode
        """
        return EngineEvalModeCtx(self, **kwargs)

    def optimizer_zero_grad(self):
        """
        Zero out gradients of all parameters before starting a new backward pass.
        """
        self.optimizer.zero_grad()
        # use use_contiguous_buffers_in_local_ddp and no overlap_dp_param_comm
        for chunk in self.module:
            # if use distributed optimizer, zero grad buffer will be handled by optimizer
            try:
                chunk.zero_grad_buffer()
            except AssertionError:
                for kind in ("bucket_groups", "expert_parallel_bucket_groups"):
                    for index, group in enumerate(getattr(chunk, kind, ())):
                        ready = getattr(group, "per_param_grad_ready_counts", {})
                        if getattr(group, "is_first_batch", False) and ready:
                            missing = group.params.difference(ready)
                            if missing:
                                names = [name for name, param in chunk.named_parameters() if param in missing]
                                logger.error(
                                    "First backward missing grad-ready hooks: rank=%s %s[%d] missing=%d/%d names=%s",
                                    torch.distributed.get_rank(),
                                    kind,
                                    index,
                                    len(missing),
                                    len(group.params),
                                    names,
                                )
                raise

    def train_batch(self, data: TensorDict, loss_function: Callable) -> Any:
        """Attach selected optimizer/module-output diagnostics to worker metrics."""
        step = getattr(self, "_parameter_metrics_step", 0) + 1
        interval = self.engine_config.hidden_state_metrics_interval
        collect = interval > 0 and (step == 1 or step % interval == 0)
        collector = (
            HiddenStateMetricsCollector(
                self.module,
                include=self.engine_config.hidden_state_metrics_include,
                chunk_size=self.engine_config.parameter_metrics_chunk_size,
                device=get_megatron_module_device(self.module),
            )
            if collect and self.engine_config.hidden_state_metrics_include
            else None
        )
        self._hidden_state_metrics_collector = collector
        try:
            with collector if collector is not None else nullcontext():
                outputs = super().train_batch(data, loss_function)
            hidden_metrics = collector.finish() if collector is not None else {}
        finally:
            self._hidden_state_metrics_collector = None
        if self.is_mp_src_rank_with_outputs():
            outputs["metrics"].update(self._optimizer_step_metrics)
            outputs["metrics"].update(hidden_metrics)
        return outputs

    def optimizer_step(self):
        """
        Perform an optimization step to update model parameters based on accumulated gradients.

        Returns:
            grad_norm (float): The norm of the gradients before clipping or update.
        """
        # forward_kl_topk leaves large fp32 vocab tensors until backward ends;
        # free cached blocks before grad-norm all_reduce to reduce OOM on tight VRAM.
        if getattr(self, "_distillation_use_topk_active", False):
            get_torch_device().empty_cache()

        # Reset MoE global aux-loss trackers (global_aux_loss / global_sym_kl_aux_loss)
        # that were accumulated during the preceding forward-backward pass. verl does not
        # call megatron's `finalize_model_grads` (which normally does this reset), so without
        # it `global_tokens_per_expert` / `ga_steps` leak across training steps and the global
        # aux loss decays toward a stale running average (new-batch weight ~ 1/ga_steps -> 0).
        # No-op for non-MoE models: reset_model_temporary_tensors guards on `hasattr`.
        from megatron.core.distributed.finalize_model_grads import reset_model_temporary_tensors

        reset_model_temporary_tensors(self.tf_config, self.module)

        interval = self.engine_config.parameter_metrics_interval
        step = getattr(self, "_parameter_metrics_step", 0) + 1
        self._parameter_metrics_step = step
        self._optimizer_step_metrics = {}
        collect = interval > 0 and (step == 1 or step % interval == 0)
        collector = (
            ParameterMetricsCollector(
                self.module,
                self.optimizer,
                include=self.engine_config.parameter_metrics_include,
                gradient_include=self.engine_config.gradient_metrics_include,
                update_include=self.engine_config.update_metrics_include,
                chunk_size=self.engine_config.parameter_metrics_chunk_size,
                is_unique=megatron_unique_parameter,
                device=get_megatron_module_device(self.module),
            )
            if collect
            and any(
                (
                    self.engine_config.parameter_metrics_include,
                    self.engine_config.gradient_metrics_include,
                    self.engine_config.update_metrics_include,
                )
            )
            else None
        )
        # prepare_grads is invoked exactly once by Megatron's own step. The
        # observer runs after reduce-scatter/unscaling and before clipping.
        from verl.utils.megatron.grad_finalize import trace_stage

        with trace_stage("optimizer_step"), collector.observe() if collector is not None else nullcontext():
            update_successful, grad_norm, num_zeros_in_grad = self.optimizer.step()
        if collector is not None and update_successful:
            self._optimizer_step_metrics = collector.finish()

        if update_successful:
            # allgather already execute in optimizer.step in new megatron
            pass
        else:
            raise NotImplementedError("Megatron optimizer step failed. This should not happen")

        return grad_norm

    def lr_scheduler_step(self):
        """
        Advance the learning rate scheduler by one step.

        Returns:
            current_lr (float or list[float]): Updated learning rate(s).
        """
        from verl.utils.megatron.optimizer import get_megatron_last_lr

        self.lr_scheduler.step(1)
        return get_megatron_last_lr(self.optimizer)

    def to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        """
        Move model parameters, optimizer states, or both to the specified device.
        Note that this function executes irrespective of offload config. It serves as manual control

        Args:
            device: Target device identifier.
            model: If True, move the model.
            optimizer: If True, move the optimizer states.
        """
        super().to(device=device, model=model, optimizer=optimizer, grad=grad)

        device_name = get_device_name()

        assert device in (device_name, "cpu")
        if device == device_name:
            if model:
                load_megatron_model_to_gpu(self.module, load_grad=grad)
            if optimizer and self.optimizer is not None:
                load_megatron_optimizer(self.optimizer)
        elif device == "cpu":
            from verl.utils.gpu_memory_diagnostics import log_gpu_memory_diagnostics

            log_gpu_memory_diagnostics("megatron/before_offload", engine=self)
            if model:
                offload_megatron_model_to_cpu(self.module)
            log_gpu_memory_diagnostics("megatron/after_model_offload", engine=self)
            if optimizer and self.optimizer is not None:
                offload_megatron_optimizer(self.optimizer)
            log_gpu_memory_diagnostics("megatron/after_offload", engine=self)
        else:
            raise ValueError(f"Invalid device type: {device}")

    def get_data_parallel_rank(self):
        if self.engine_config.dynamic_context_parallel:
            # in order to let every dp-cp group has full data to split, we set dp=1
            return 0
        return mpu.get_data_parallel_rank()

    def get_data_parallel_size(self):
        if self.engine_config.dynamic_context_parallel:
            # in order to let every dp-cp group has full data to split, we set dp=1
            return 1
        return mpu.get_data_parallel_world_size()

    def get_data_parallel_group(self):
        if self.engine_config.dynamic_context_parallel:
            # The replicated DCP batch is one logical data-parallel replica.
            return mpu.get_dynamic_data_context_parallel_groups(group_size=1)
        return mpu.get_data_parallel_group()

    def get_model_parallel_group(self):
        return mpu.get_model_parallel_group()

    def get_context_parallel_group(self):
        return mpu.get_context_parallel_group()

    def save_checkpoint(
        self,
        local_path: str,
        hdfs_path: str | None = None,
        global_step: int = 0,
        max_ckpt_to_keep: int | None = None,
        **kwargs,
    ) -> None:
        """
        Save model, optimizer, and scheduler states to a checkpoint.

        Args:
            local_path: Local filesystem path to save checkpoint.
            hdfs_path: Optional HDFS path to copy checkpoint.
            global_step: Integer training step number for naming.
            max_ckpt_to_keep: Maximum number of recent checkpoints to retain.
        """
        origin_module_device = get_megatron_module_device(self.module)
        if self._is_offload_param or origin_module_device == "cpu":
            load_megatron_model_to_gpu(self.module, load_grad=True)
        self.checkpoint_mananager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )
        torch.distributed.barrier()
        if self._is_offload_param:
            offload_megatron_model_to_cpu(self.module)

    def load_checkpoint(
        self, local_path: str, hdfs_path: str | None = None, del_local_after_load: bool = True, **kwargs
    ) -> None:
        """
        Load model, optimizer, and scheduler states from a checkpoint.

        Args:
            local_path: Local filesystem path of the checkpoint.
            hdfs_path: Optional HDFS path where checkpoint is stored.
            del_local_after_load: Whether to delete local copy after loading.
        """
        if self._is_offload_param:
            load_megatron_model_to_gpu(self.module)
        self.checkpoint_mananager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )
        if self._is_offload_param:
            offload_megatron_model_to_cpu(self.module)
        if self._is_offload_optimizer:
            offload_megatron_optimizer(self.optimizer)

    def _routed_num_tokens(self, data: TensorDict) -> torch.Tensor:
        """Real (unpadded) tokens fed to the MoE router: attention_mask in the padded RL
        path, else the packed input_ids count in the no-padding SFT path. Not loss_mask,
        which counts response tokens only and would under-normalize the router loss."""
        attention_mask = data.get("attention_mask", None)
        if attention_mask is not None:
            return attention_mask.sum()
        input_ids = data["input_ids"]
        if input_ids.is_nested:
            return input_ids.offsets()[-1]
        return torch.tensor(input_ids.numel(), device=input_ids.device)

    def forward_backward_batch(self, data: TensorDict, loss_function: Callable, forward_only=False) -> Any:
        self._distillation_use_topk_active = tu.get_non_tensor_data(data, key="distillation_use_topk", default=False)
        tu.assign_non_tensor(data, sp_size=self.engine_config.context_parallel_size)

        _check_dcp_unsupported_features(self.engine_config, self.model_config, batch=data)

        # compute num_tokens in global batch for loss normalization
        loss_mask = data["loss_mask"]
        batch_num_tokens = (loss_mask.values().sum() if loss_mask.is_nested else loss_mask.sum()).to(get_device_id())
        if not self.engine_config.dynamic_context_parallel:
            torch.distributed.all_reduce(
                batch_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
            )
        tu.assign_non_tensor(data, batch_num_tokens=batch_num_tokens.item())
        tu.assign_non_tensor(data, dp_size=self.get_data_parallel_size())

        # Global routed-token count for the per-token-loss regime (consumed in
        # postprocess_micro_batch_func). Static CP replicates real tokens inside
        # each CP group, so one DP all-reduce yields the global value; the DCP
        # batch is replicated across the whole DPxCP plane, so the local count
        # already is the global one.
        if self.tf_config is not None and self.tf_config.calculate_per_token_loss:
            routed_num_tokens = self._routed_num_tokens(data).to(get_device_id())
            if not self.engine_config.dynamic_context_parallel:
                torch.distributed.all_reduce(
                    routed_num_tokens, op=torch.distributed.ReduceOp.SUM, group=self.get_data_parallel_group()
                )
            tu.assign_non_tensor(data, routed_num_tokens=routed_num_tokens.item())

        # BSHD path only: pad every micro-batch to the mini-batch's global max seq_len so the
        # padded `s_q` is shared -> cuDNN plan built once per shape. Raw (unaligned)
        # max; TP/CP/FP8 alignment is applied inside preprocess_bshd_engine.
        pad_bshd_to_minibatch_max = self.engine_config.pad_bshd_to_minibatch_max
        global_max_seqlen = None
        if pad_bshd_to_minibatch_max and not self.engine_config.use_remove_padding and "input_ids" in data.keys():
            input_ids_for_max = data["input_ids"]
            if input_ids_for_max.is_nested:
                global_max_seqlen = int(input_ids_for_max.offsets().diff().max().item())

        vpp_size = mpu.get_virtual_pipeline_model_parallel_world_size()
        if vpp_size is not None and vpp_size > 1:
            num_batches_divided_by = self.tf_config.microbatch_group_size_per_vp_stage
        else:
            num_batches_divided_by = None

        dcp_group = None
        if self.engine_config.dynamic_context_parallel:
            dcp_group = mpu.get_data_parallel_group(with_context_parallel=True)
            cp_layout = (
                "contiguous"
                if getattr(self.tf_config, "experimental_attention_variant", None) == "dsv4_hybrid"
                else "zigzag"
            )
            min_local_rows = (
                self.tf_config.csa_window_size
                if cp_layout == "contiguous" and self.engine_config.use_fused_kernels
                else None
            )
            scheduler = DynamicCPScheduler(
                max_seqlen_per_dp_cp_rank=self.engine_config.max_seqlen_per_dp_cp_rank,
                dp_size=mpu.get_data_parallel_world_size(),
                cp_size=mpu.get_context_parallel_world_size(),
            )
            micro_batches = scheduler.schedule(
                data,
                dcp_group,
                tp_size=mpu.get_tensor_model_parallel_world_size(),
                cp_layout=cp_layout,
                min_local_rows=min_local_rows,
            )
            indices = None
        else:
            micro_batches, indices = prepare_micro_batches(
                data=data,
                dp_group=self.get_data_parallel_group(),
                num_batches_divided_by=num_batches_divided_by,
                same_micro_num_in_dp=True,
                min_num_micro_batch=None,
                # Fixed-size chunking has special multimodal fallback handling.
                # Keep that path unchanged; defer dynamic selections only.
                lazy=self.engine_config.use_dynamic_bsz,
            )

        if num_batches_divided_by is not None:
            assert len(micro_batches) % num_batches_divided_by == 0, (
                f"micro_batches {micro_batches} must be divisible by num_batches_divided_by "
                f"{num_batches_divided_by} for megatron backend"
            )

        # compute input shapes for pp stages
        n_micro_batch = len(micro_batches)

        enable_routing_replay = tu.get_non_tensor_data(data, key="enable_routing_replay", default=False)
        if self.routing_reweight.active and not self.enable_routing_reweight:
            enable_routing_replay = False
        record_r2_routes = (
            enable_routing_replay
            and forward_only
            and self.engine_config.router_replay.mode == "R2"
            and data.get("routed_experts", None) is None
        )

        replay_cfg = self.engine_config.router_replay
        diagnostic_pass = tu.get_non_tensor_data(data, "logprob_decomposition_route", default=None) is not None
        margin_mode = enable_routing_replay and replay_cfg.mode == "R2.5"
        record_selected = replay_locked = False
        micro_batch_metadata = dict(num_micro_batch=n_micro_batch)
        if margin_mode:
            apply_margin, record_selected, replay_locked = margin_replay_options(
                replay_cfg, forward_only=forward_only, diagnostic_pass=diagnostic_pass
            )
            micro_batch_metadata["apply_replay_margin"] = apply_margin
            micro_batch_metadata["replay_locked_old"] = replay_locked
        capture_routes = record_r2_routes or record_selected
        route_output_key = "r25_old_experts" if record_selected else "routed_experts"
        micro_batch_metadata["record_r2_routes"] = capture_routes
        if global_max_seqlen is not None:
            micro_batch_metadata["forced_max_seqlen"] = global_max_seqlen

        # Static CP/TP restores identical route maps on every rank. Only the
        # output leader's PP group needs to retain and merge them on the CPU.
        # DCP has per-rank sample assignments and keeps its existing collection.
        retain_router_maps = self._should_retain_router_maps()
        self._retain_router_maps = retain_router_maps

        forward_backward_func = get_forward_backward_func()

        postprocess_micro_batch_func = partial(
            self.postprocess_micro_batch_func,
            forward_only=forward_only,
            loss_function=loss_function,
        )

        tu.assign_non_tensor(data, num_micro_batch=n_micro_batch)

        forward_step = partial(
            self.forward_step,
            logits_processor_func=loss_function,
            postprocess_micro_batch_func=postprocess_micro_batch_func,
        )
        hidden_collector = getattr(self, "_hidden_state_metrics_collector", None)
        if hidden_collector is not None and not diagnostic_pass:
            # The scheduler invokes this wrapper only for original forwards.
            # Backward checkpoint recomputation runs with recording disabled.
            forward_step = hidden_collector.wrap_forward_step(forward_step)

        observe_drift = tu.get_non_tensor_data(data, key="observe_routing_drift", default=False)
        if self.enable_routing_reweight:
            if "routed_experts" not in data:
                raise ValueError("routing_reweight requires rollout routed_experts and old-logprob recomputation")
            if getattr(self.tf_config, "moe_router_score_function", "softmax") != "softmax":
                raise ValueError("routing_reweight currently requires a softmax MoE router")
        elif self.routing_reweight.active and not self.enable_routing_reweight:
            observe_drift = False
        # Drift is collected during replay, or in disabled-mode observe-only
        # operation. R2 RECORD does not have vLLM routes to compare.
        drift_enabled = (enable_routing_replay or observe_drift) and self.engine_config.router_replay.drift_metric
        # Locked updates receive selected old IDs, not rollout IDs. Never label
        # their disagreement as rollout drift. The old pass still reports it.
        if diagnostic_pass or replay_locked:
            drift_enabled = False
        # Only collect weights for actor-loss calls.  Forward-only log-prob
        # calls have no loss callback that can consume the PP payload.
        # Covers both REIS (soft regret weight) and token dropout (hard 0/1
        # mismatch weight); the mode switch is set alongside the flag. The
        # π_new-vs-π_old drift log shares this path (RSPO's Eq. (5) signal,
        # logging only).
        routing_signal_enabled = (
            (enable_routing_replay or observe_drift)
            and (
                self.enable_rspo
                or self.enable_regret_is
                or self.enable_token_dropout
                or self.enable_pinew_piold_drift
                or self.enable_routing_reweight
            )
            and loss_function is not None
        )
        # RSPO and the π_new-vs-π_old drift log both need the frozen pass to
        # cache the old-policy router probabilities on the old experts.
        router_reference_enabled = (
            (self.enable_rspo or self.enable_pinew_piold_drift or self.enable_routing_reweight)
            and forward_only
            and loss_function is None
            and not diagnostic_pass
        )
        if enable_routing_replay:
            # Set to REPLAY mode: for R3 mode or actor update phase in R2 mode
            RouterReplay.set_global_router_replay_action(
                RouterReplayAction.REPLAY_FORWARD, cache_backward_routes=not forward_only
            )
            if record_r2_routes:
                # In R2 mode, forward_only calls (e.g., compute_log_probs) need to record routing information
                RouterReplay.set_global_router_replay_action(RouterReplayAction.RECORD)
                # RECORD mode records Megatron's own routing — drift comparison
                # against vLLM's routing is not applicable here.
                drift_enabled = False
        elif observe_drift:
            RouterReplay.set_global_router_replay_action(RouterReplayAction.OBSERVE)
        # Observation is also used by loss corrections; it must not implicitly
        # enable metric collection when router_replay.drift_metric is disabled.
        RouterReplay.set_drift_metric_enabled(
            drift_enabled, router_logit_metrics=self.engine_config.router_replay.router_logit_metrics
        )
        if self.enable_routing_reweight:
            for _, router in iter_model_routers(self.module):
                router.routing_reweight_config = self.routing_reweight
        if routing_signal_enabled:
            RouterReplay.set_regret_collection_enabled(True)
            RouterReplay.set_token_dropout_mode(self.enable_token_dropout)
            RouterReplay.set_rspo_mode(self.enable_rspo)
            RouterReplay.set_pinew_piold_mode(self.enable_pinew_piold_drift)
            self._start_pipeline_regret_exchange()
        if router_reference_enabled:
            RouterReplay.set_old_probs_collection_enabled(True)
        self._collect_rspo_reference_active = router_reference_enabled
        # On the forward-only old-logprob pass the actor weights are
        # identical to rollout, so its native top-k is the π_old baseline.
        # Record it and ship it through the batch as ``old_native_experts``;
        # update passes use it for the RSPO/policy anchor as well as native
        # routing drift metrics. The loss anchor must survive with metrics off.
        self._native_baseline_active = (
            (drift_enabled or router_reference_enabled) and forward_only and not record_selected
        )
        if self._native_baseline_active:
            RouterReplay.set_native_baseline_capture_enabled(True)

        # batch should be a list of batches inside micro-batches
        batch_generator = make_batch_generator(
            micro_batches, vpp_size=len(self.module), micro_batch_metadata=micro_batch_metadata
        )

        # TODO: we may use the new schedule instead
        # for flash-attn: (seq_len, batch_size, hidden_size) = (mbs*seq_len, 1, hidden_size)
        from verl.utils.megatron.grad_finalize import trace_stage, trace_update_stage
        from verl.utils.megatron.r3_profile import profile_schedule

        label = tu.get_non_tensor_data(data, "r3_balance_label", None)
        with (
            trace_stage(f"schedule forward_only={forward_only} micro_batches={n_micro_batch}"),
            profile_schedule(
                self, forward_step, label, forward_only, mpu.get_expert_model_parallel_rank() if label else None
            ) as scheduled_forward,
        ):
            losses_reduced = forward_backward_func(
                forward_step_func=scheduled_forward,
                data_iterator=batch_generator,
                model=self.module,
                num_microbatches=n_micro_batch,
                seq_length=1,  # the communication shape is obtained via p2p comm
                micro_batch_size=1,  # the communication shape is obtained via p2p comm
                forward_only=forward_only,
            )
        self._collect_rspo_reference_active = False
        native_baseline_active = self._native_baseline_active
        self._native_baseline_active = False
        if native_baseline_active:
            RouterReplay.set_native_baseline_capture_enabled(False)

        if self.model_config.mtp.enable and mpu.is_pipeline_last_stage(ignore_virtual=True):
            # All CP ranks must participate in the all_reduce inside get_megatron_mtp_loss,
            # because save_loss_to_tracker uses avg_group=DP+CP group.
            # Only collect metrics on the src rank afterward.
            metrics = get_megatron_mtp_loss(n_micro_batch)
            if self.is_mp_src_rank_with_outputs():
                if "metrics" not in losses_reduced[0]:
                    losses_reduced[0]["metrics"] = {}
                losses_reduced[0]["metrics"].update(metrics)

        if (capture_routes or native_baseline_active) and retain_router_maps:
            if not self.mini_layer_topk_idx_list:
                raise RuntimeError("Router capture completed without recording any routes.")
            if self.tf_config.virtual_pipeline_model_parallel_size is not None:
                # config = self.actor_module[0].module.module.config
                vp_size = len(self.module)
                microbatch_group_size_per_vp_stage = self.tf_config.microbatch_group_size_per_vp_stage
                bs = n_micro_batch
                topk_idx_td = reorder_and_merge_vpp_layers(
                    self.mini_layer_topk_idx_list, bs, vp_size, microbatch_group_size_per_vp_stage
                )
            else:
                topk_idx_td = merge_nested_router_maps(self.mini_layer_topk_idx_list)
            self.mini_layer_topk_idx_list = []

            layers_topk_idx = pp_gather(topk_idx_td, self.tf_config)
            use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)
            if use_dynamic_bsz and indices is not None:
                layers_topk_idx = restore_dynamic_batch(layers_topk_idx, indices)
            if dcp_group is not None and mpu.is_pipeline_last_stage(ignore_virtual=True):
                # This rank only recorded routes for its scheduled samples, in
                # micro-batch order. Hand them per micro-batch to the leader
                # collection below, which restores the original sample order.
                if capture_routes:
                    _attach_dcp_recorded_routes(losses_reduced, layers_topk_idx, output_key=route_output_key)
                if native_baseline_active:
                    _attach_dcp_recorded_routes(losses_reduced, layers_topk_idx, output_key="old_native_experts")

        if router_reference_enabled and retain_router_maps:
            if self.tf_config.virtual_pipeline_model_parallel_size is not None:
                vp_size = len(self.module)
                old_router_probs = reorder_and_merge_vpp_layers(
                    self.mini_layer_topk_prob_list,
                    n_micro_batch,
                    vp_size,
                    self.tf_config.microbatch_group_size_per_vp_stage,
                    dtype=None,
                )
            else:
                old_router_probs = merge_nested_router_maps(self.mini_layer_topk_prob_list, dtype=None)
            self.mini_layer_topk_prob_list = []
            old_router_probs = pp_gather(old_router_probs, self.tf_config)
            use_dynamic_bsz = tu.get_non_tensor_data(data=data, key="use_dynamic_bsz", default=True)
            if use_dynamic_bsz and indices is not None:
                old_router_probs = restore_dynamic_batch(old_router_probs, indices)
            if self.enable_routing_reweight:
                old_router_probs, routing_system_delta = split_routing_reference(
                    old_router_probs, self._get_num_moe_layers(), self.tf_config.moe_router_topk
                )
            if dcp_group is not None and mpu.is_pipeline_last_stage(ignore_virtual=True):
                _attach_dcp_recorded_routes(losses_reduced, old_router_probs, output_key="old_router_probs")
                if self.enable_routing_reweight:
                    _attach_dcp_recorded_routes(losses_reduced, routing_system_delta, output_key="routing_system_delta")

        output = {}
        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            with trace_update_stage("postprocess_batch"):
                if dcp_group is not None:
                    output = postprocess_dynamic_cp_batch(
                        losses_reduced, len(data), dcp_group, include_model_output=self.is_mp_src_rank_with_outputs()
                    )
                else:
                    output = postprocess_batch_func(output_lst=losses_reduced, indices=indices, data=data)
            if capture_routes and dcp_group is None and retain_router_maps:
                output["model_output"][route_output_key] = layers_topk_idx
            if native_baseline_active and dcp_group is None and retain_router_maps:
                output["model_output"]["old_native_experts"] = layers_topk_idx
            if router_reference_enabled and dcp_group is None and retain_router_maps:
                output["model_output"]["old_router_probs"] = old_router_probs
                if self.enable_routing_reweight:
                    output["model_output"]["routing_system_delta"] = routing_system_delta
            if self.routing_reweight.active and not self.enable_routing_reweight and forward_only:
                # Empty references let both trainer transports treat dense models
                # identically; no routing correction enters their loss.
                ids = data["input_ids"]
                empty = torch.empty((ids.values().numel(), 0, 1), device=ids.device)
                output["model_output"]["old_router_probs"] = torch.nested.nested_tensor_from_jagged(
                    empty, offsets=ids.offsets()
                )
                output["model_output"]["old_native_experts"] = torch.nested.nested_tensor_from_jagged(
                    empty.long(), offsets=ids.offsets()
                )
                output["model_output"]["routing_system_delta"] = torch.zeros_like(ids, dtype=torch.float32)

        # Route drift: gather stats after forward_backward and convert them
        # to final ratio metrics. All ranks must call gather_and_clear_drift_stats
        # (collective all-reduce across TP×PP), but only the last PP stage
        # adds them to the output metrics dict.
        if drift_enabled:
            drift_result = gather_and_clear_drift_stats(
                self.tf_config, router_logit_metrics=replay_cfg.router_logit_metrics, margin_metrics=margin_mode
            )
            if drift_result is not None and mpu.is_pipeline_last_stage(ignore_virtual=True):
                for stats, prefix in (
                    (drift_result["drift"], "routing_drift"),
                    (drift_result["policy_drift"], "routing_drift/policy"),
                ):
                    if stats is not None:
                        output["metrics"].update(format_drift_metrics(stats, prefix=prefix))
                output["metrics"].update(drift_result["router_metrics"])
            RouterReplay.set_drift_metric_enabled(False)

        if enable_routing_replay or observe_drift:
            RouterReplay.clear_global_indices()
            RouterReplay.clear_global_router_replay_action()
        if routing_signal_enabled:
            self._finish_pipeline_regret_exchange()
            RouterReplay.set_regret_collection_enabled(False)
            RouterReplay.set_token_dropout_mode(False)
            RouterReplay.set_rspo_mode(False)
            RouterReplay.set_pinew_piold_mode(False)
        if router_reference_enabled:
            RouterReplay.set_old_probs_collection_enabled(False)
        if self.enable_routing_reweight:
            for _, router in iter_model_routers(self.module):
                router.routing_reweight_config = None
        return output

    def _mbridge_export_tasks(self):
        """Cache static export tasks while preserving Bridge's specialized FP8 task planning."""
        if getattr(self.bridge, "export_weight_dtype", None) == "fp8":
            return None
        if self._hf_export_tasks is None:
            self._hf_export_tasks = self.bridge.get_conversion_tasks(self.module)
        return self._hf_export_tasks

    def _warm_up_regret_transport(self):
        """Force creation of the tp-pp p2p NCCL communicator at engine init.

        NCCL p2p communicators are created lazily at first use, and that
        creation is a *blocking rendezvous* between the pair (both ranks must
        enter ``ncclCommInitRank`` before either returns).  Triggering it
        inside the pipeline schedule deadlocks: the sender's first ``isend``
        blocks before Megatron can send the activation, so the receiver never
        reaches its matching op (this exact pattern deadlocked update_actor at
        its first microbatch in run 0903_202244, and reproduces locally).
        Engine init is a symmetric point with no pipeline traffic, so the
        1-element exchange below always completes.
        """
        pp_size = mpu.get_pipeline_model_parallel_world_size()
        if pp_size == 1:
            return
        if mpu.get_tensor_model_parallel_world_size() > 1:
            raise RuntimeError(
                "Routing-regret IS with PP > 1 currently requires tensor_model_parallel_size == 1 "
                "(the tp-pp pair transport assumes one rank per PP stage)."
            )
        group = mpu.get_model_parallel_group()
        pp_ranks = torch.distributed.get_process_group_ranks(mpu.get_pipeline_model_parallel_group())
        dummy = torch.zeros(1, dtype=torch.float32, device=get_device_id())
        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            for src_pp_rank in range(pp_size - 1):
                torch.distributed.recv(dummy, src=pp_ranks[src_pp_rank], group=group)
        else:
            torch.distributed.send(dummy, dst=pp_ranks[pp_size - 1], group=group)
        logger.info(f"Routing-regret PP transport warmed up on the tp-pp group: pp_ranks={list(pp_ranks)}")

    def _start_pipeline_regret_exchange(self):
        """Start one PP-safe cross-layer regret collection window.

        Each stage sends its detached local layer sum to the final PP stage
        for every microbatch.  The final stage then owns the true cross-layer
        sum immediately before its loss callback, without changing Megatron's
        activation P2P schedule.
        """
        self._pipeline_regret_send_works = []
        self._pipeline_regret_send_tensors = []
        self._pipeline_regret_last_stage_queue = []
        self._pipeline_regret_exchange_active = True
        if self.enable_routing_reweight:
            self._routing_vp_counters = [0] * len(self.module)
            self._routing_vp_partial = {}

    def _accumulate_routing_vp_signal(self, local, vp_rank):
        """Sum virtual chunks of the same microbatch before the existing PP send.

        Each chunk iterates the same microbatches in order, even when chunk
        forwards interleave. A send only at the last chunk precedes that
        chunk's activation send, retaining the PP transport's ordering.
        """
        vp_rank = vp_rank or 0
        mb_index = self._routing_vp_counters[vp_rank]
        self._routing_vp_counters[vp_rank] += 1
        previous, count = self._routing_vp_partial.pop(mb_index, (torch.zeros_like(local), 0))
        if count != vp_rank or previous.shape != local.shape:
            raise RuntimeError("Routing VPP microbatch/chunk order or token shape mismatch")
        local = local + previous
        if vp_rank == len(self.module) - 1:
            return local
        self._routing_vp_partial[mb_index] = (local, count + 1)
        return None

    def _finish_pipeline_regret_exchange(self):
        if self.enable_routing_reweight and self._routing_vp_partial:
            raise RuntimeError("Routing VPP reduction has unconsumed microbatches")
        for work in self._pipeline_regret_send_works:
            work.wait()
        self._pipeline_regret_send_works = []
        self._pipeline_regret_send_tensors = []
        self._pipeline_regret_exchange_active = False
        if self._pipeline_regret_last_stage_queue:
            raise RuntimeError(
                "Unconsumed pipeline routing-regret tensors: PP microbatch order does not match loss callbacks."
            )

    def _exchange_pipeline_token_regret(self, input_ids: torch.Tensor, local_regret=None, local_cp_size=None):
        """Collect the local regret sum and deliver it to the final PP stage.

        All PP ranks make one call per microbatch, inside ``forward_step``.
        A stage that has no MoE layers contributes a zero vector, which keeps
        uneven PP layouts safe.

        Transport requirements, each learned from a burned production run:

        * Run on Megatron's tp-pp group (``mpu.get_model_parallel_group()``;
          with TP=1 its membership is exactly the PP pair), NOT on the PP
          group and NOT on an ad-hoc ``new_group``:
          - Untagged p2p on the PP group FIFO-cross-wires with Megatron's
            activation sends → NaN ``pg_loss``.
          - ``new_group(use_local_synchronization=True)`` hashes the group
            name with the calling process's local pg count, which differs
            across PP stages (position-embedding group covers only the first
            stage) → the pair rendezvous on different store keys → 30-min
            DistStoreError (run 0902_213608).
          - A symmetric all_reduce here is NOT safe either: stage-0 issues it
            before Megatron sends the activation, stage-1 only after it
            received it — coupling the collective's completion to the
            schedule deadlocks NCCL mid-update (run 0903_202244).
        * The exchange must stay ASYMMETRIC p2p: the sender's ``isend`` is
          issued inside its forward_step, which strictly precedes Megatron's
          send_forward of that microbatch, which strictly precedes the last
          stage's forward_step.  So by the time the last stage posts its
          ``recv``, the matching ``isend`` is already enqueued — provably
          cycle-free, on every schedule (1F1B, warmup, steady state).
        * The mp group is created collectively by Megatron, so its name is
          identical on every rank, and the lazy 2-rank p2p communicator
          creation (sender-first store rendezvous) is safe: Megatron's own PP
          p2p communicator is created exactly this way mid-run.
        """
        if local_regret is None:
            local_regret = RouterReplay.pop_cross_layer_token_regret()
            if local_regret is not None:
                # Router signals still use the SP/CP-local padded layout. Restore
                # input token order before PP transport, including on PP=1.
                # Explicit local_regret (routing reweight) is already restored.
                local_regret = (
                    restore_router_token_values(local_regret[:, None], input_ids, self.tf_config, local_cp_size)
                    .values()
                    .squeeze(-1)
                )
        if local_regret is None:
            if not input_ids.is_nested:
                raise RuntimeError("Routing-regret PP transport requires packed input_ids.")
            local_regret = torch.zeros(input_ids.values().numel(), dtype=torch.float32, device=input_ids.device)

        pp_group = mpu.get_pipeline_model_parallel_group()
        pp_size = mpu.get_pipeline_model_parallel_world_size()
        if pp_size == 1:
            self._pipeline_regret_last_stage_queue.append(local_regret)
            return

        tp_size = mpu.get_tensor_model_parallel_world_size()
        if tp_size > 1:
            # The mp group then spans 2*tp ranks and the simple pair exchange
            # below would mismatch.  Fail fast instead of corrupting.
            raise RuntimeError(
                "Routing-regret IS with PP > 1 currently requires tensor_model_parallel_size == 1 "
                "(the tp-pp pair transport assumes one rank per PP stage)."
            )

        regret_group = mpu.get_model_parallel_group()
        if mpu.is_pipeline_last_stage(ignore_virtual=True):
            total_regret = local_regret
            for src_pp_rank in range(pp_size - 1):
                src_global_rank = torch.distributed.get_process_group_ranks(pp_group)[src_pp_rank]
                received = torch.empty_like(local_regret)
                torch.distributed.recv(received, src=src_global_rank, group=regret_group)
                total_regret = total_regret + received
            self._pipeline_regret_last_stage_queue.append(total_regret)
        else:
            last_global_rank = torch.distributed.get_process_group_ranks(pp_group)[pp_size - 1]
            # ``isend`` does not own the tensor storage. Keep the buffer alive
            # until ``_finish_pipeline_regret_exchange`` waits on its work.
            self._pipeline_regret_send_tensors.append(local_regret)
            self._pipeline_regret_send_works.append(
                torch.distributed.isend(local_regret, dst=last_global_rank, group=regret_group)
            )

    def _pop_pipeline_token_regret(self) -> torch.Tensor | None:
        if not getattr(self, "_pipeline_regret_exchange_active", False):
            return RouterReplay.pop_cross_layer_token_regret()
        if not mpu.is_pipeline_last_stage(ignore_virtual=True) or not self._pipeline_regret_last_stage_queue:
            return None
        return self._pipeline_regret_last_stage_queue.pop(0)

    def _get_num_moe_layers(self) -> int:
        """Total MoE layer count of the model, cached after first use.

        verl's HF→mcore config converters build ``moe_layer_freq`` as a
        0/1-per-layer list, so the sum is the exact MoE layer count.  The int
        form follows mcore's uniform-frequency convention.  The count is the
        full-model total regardless of PP/VP chunking, matching the
        cross-stage regret sum the ratio is computed against.
        """
        if self._num_moe_layers is None:
            freq = self.tf_config.moe_layer_freq
            if self.enable_routing_reweight:
                num_moe_layers = sum(is_moe_layer(self.tf_config, i) for i in range(self.tf_config.num_layers))
            elif isinstance(freq, (list, tuple)):
                num_moe_layers = int(sum(freq))
            elif isinstance(freq, int) and freq >= 1:
                num_moe_layers = self.tf_config.num_layers // freq
            else:
                num_moe_layers = 0
            if (self.enable_rspo or self.enable_token_dropout) and num_moe_layers == 0:
                raise RuntimeError(
                    "RSPO/token dropout is enabled but the model reports zero MoE layers "
                    f"(moe_layer_freq={freq!r}, num_layers={self.tf_config.num_layers}); "
                    "cannot normalize the per-layer mismatch count into a ratio."
                )
            self._num_moe_layers = num_moe_layers
        return self._num_moe_layers

    def get_per_tensor_param(self, base_sync_done=False, **kwargs):
        peft_config = None
        non_merge_lora_sync = self.peft_cls is not None and not self.model_config.lora.get("merge", False)
        adapter_only = base_sync_done and non_merge_lora_sync
        if non_merge_lora_sync:
            peft_config = build_peft_config_for_vllm(self.model_config.lora)
        # when lora adapter only, we only load adapter weights when base sync is done, otherwise load all weights
        load_megatron_model_to_gpu(self.module, load_grad=False, load_frozen_params=not adapter_only)
        if adapter_only:
            per_tensor_param = self.bridge.export_adapter_weights(self.module)
        else:
            conversion_tasks = self._mbridge_export_tasks()
            per_tensor_param = (
                self.bridge.export_hf_weights(
                    self.module,
                    conversion_tasks=conversion_tasks,
                    merge_adapter_weights=False,
                )
                if non_merge_lora_sync
                else self.bridge.export_hf_weights(self.module, conversion_tasks=conversion_tasks)
            )

        # QAT: process weights through QATWeightExporter for quantized weight sync to vLLM
        if self._qat_enabled:
            from verl.utils.modelopt import export_qat_weights

            per_tensor_param = export_qat_weights(per_tensor_param, self.module, self._qat_config.mode, self.bridge)

        return per_tensor_param, peft_config

    def _mcore_export_index(self):
        """Build (once) the per-parameter delta export index: geometry specs and
        form-B probes derived from the bridge's conversion tasks. See
        :mod:`verl.workers.engine.megatron.delta_export`."""
        index = getattr(self, "_delta_export_index", None)
        if index is None:
            from .delta_export import build_export_index

            assert self.peft_cls is None, "megatron delta_sharded does not support LoRA"
            self._delta_slot_cache: dict = {}
            index = build_export_index(self.bridge, self.module, self._delta_slot_cache)
            self._delta_export_index = index
            self._delta_export_by_name = {rec.megatron_name: rec for rec in index}
        return index

    def get_per_tensor_param_shard(self, **kwargs):
        """Yield each rank's *local* mcore shard ``(name, local_flat_bf16,
        ShardSpec)`` -- the spec carries only the wire merge group (the
        comm-stubbed probe owns all shard geometry). Pure export, no side
        effects. Params owned by another pipeline stage yield an empty shard
        (zero-count lockstep rows; see the index builder)."""
        load_megatron_model_to_gpu(self.module, load_grad=False)
        index = self._mcore_export_index()

        def _gen():
            empty = torch.empty(0, dtype=torch.bfloat16, device=get_device_id())
            for rec in index:
                if rec.param is None:
                    yield rec.megatron_name, empty, rec.spec
                    continue
                local = rec.param.data
                if local.is_floating_point() and local.dtype != torch.bfloat16:
                    local = local.to(torch.bfloat16)
                yield rec.megatron_name, local.reshape(-1), rec.spec

        return _gen(), None

    def _hf_delta_entry(self, name, spec, place, lidx, lval):
        """mcore's per-param entry builder: probe the bridge's own converter
        (comm-stubbed copy -- real group sizes, gathers synthesized locally)
        with NaN sentinels -- see
        :func:`verl.workers.engine.megatron.delta_export.mcore_hf_delta_entry`."""
        from .delta_export import mcore_hf_delta_entry

        rec = self._delta_export_by_name[name]
        return mcore_hf_delta_entry(rec, place, lidx, lval, self._delta_slot_cache)

    def get_per_tensor_param_delta_shard(self, **kwargs):
        """Yield the delta engine's steady payloads -- FINAL HF-coordinate entries
        per mcore parameter (see the FSDP engine's method of the same name for the
        contract; MegatronEngine extends BaseEngine directly, so the thin wrapper
        is repeated here). Requires a prior :meth:`prime_delta_snapshots` call."""
        from ..utils import hf_delta_export

        self._delta_shard_snap = getattr(self, "_delta_shard_snap", {})
        gen, _ = self.get_per_tensor_param_shard()
        return hf_delta_export(gen, self._delta_shard_snap, self._hf_delta_entry), None

    def disable_adapter(self) -> ContextManager:
        return self.peft_cls.disable_adapter(self.module)

    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        raise NotImplementedError("forward_step must be implemented in subclass")

    def postprocess_micro_batch_func(self, output, data: TensorDict, forward_only: bool, loss_function):
        raise NotImplementedError("postprocess_micro_batch_func must be implemented in subclass")


class EngineEvalModeCtx(BaseEngineCtx):
    def __init__(self, engine: MegatronEngine, **kwargs):
        super().__init__(engine=engine, mode="eval", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, MegatronEngine)
        super().__enter__()
        # mcore module is a list of model chunk in each vpp stage
        for module in self.engine.module:
            module.eval()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, MegatronEngine)
        super().__exit__(exc_type, exc_value, traceback)


class EngineTrainModeCtx(BaseEngineCtx):
    def __init__(self, engine: MegatronEngine, **kwargs):
        super().__init__(engine=engine, mode="train", **kwargs)

    def __enter__(self):
        assert isinstance(self.engine, MegatronEngine)
        super().__enter__()
        # mcore module is a list of model chunk in each vpp stage
        for module in self.engine.module:
            module.train()

    def __exit__(self, exc_type, exc_value, traceback):
        assert isinstance(self.engine, MegatronEngine)
        if self.zero_grad_on_exit or exc_type is not None:
            self.engine.optimizer_zero_grad()
        super().__exit__(exc_type, exc_value, traceback)


@EngineRegistry.register(model_type="language_model", backend="megatron")
class MegatronEngineWithLMHead(MegatronEngine):
    def prepare_model_inputs(self, batch: TensorDict):
        input_ids = batch["input_ids"]
        loss_mask = batch["loss_mask"].to(bool)
        multi_modal_inputs = extract_multi_modal_inputs(batch.get("multi_modal_inputs", []))

        routed_experts = batch.get("routed_experts", None)
        old_router_probs = batch.get("old_router_probs", None)
        old_native_experts = batch.get("old_native_experts", None)

        return {
            "input_ids": input_ids,
            "attention_mask": batch.get("attention_mask", None),
            "loss_mask": loss_mask,
            "multi_modal_inputs": multi_modal_inputs,
            "routed_experts": routed_experts,
            "old_router_probs": old_router_probs,
            "old_native_experts": old_native_experts,
        }

    def prepare_model_outputs(self, output: dict, data: TensorDict):
        return output

    def _lm_head_logits_processor(
        self,
        logits,
        label,
        temperature,
        *,
        calculate_sum_pi_squared: bool,
        calculate_entropy: bool,
        distillation_use_topk: bool,
        distillation_only: bool,
        logits_processor_func: Callable,
        batch: TensorDict,
        data_format: str,
        sc_topk_ids=None,
        sc_topk_logprobs=None,
    ):
        assert logits.shape[:2] == label.shape[:2]
        # avoid non-positive temperature such as padding
        temperature[temperature <= 0] = 1e-8
        assert torch.all(temperature > 0).item(), f"temperature tensor must be positive. Got {temperature}"
        logits.div_(temperature.unsqueeze(dim=-1).to(logits.dtype))
        ret = {}
        if sc_topk_ids is not None:
            from verl.utils.score_centering import score_centering_log_probs

            if mpu.get_tensor_model_parallel_world_size() != 1:
                raise NotImplementedError("Score centering currently requires actor TP=1")
            ret["log_probs"], ret["score_centering_correction"] = score_centering_log_probs(
                logits, label, sc_topk_ids, sc_topk_logprobs
            )
        # sum_pi_squared is non-destructive — must run before vocab_parallel_entropy.
        if calculate_sum_pi_squared:
            ret["sum_pi_squared"] = vocab_parallel_sum_pi_squared(logits)
        if calculate_entropy:
            logits_bak = logits.clone()
            # # disable the hint until the fused_kernel is optimized for triton>=3.3
            # if torch.distributed.get_rank() == 0:
            #     logger.warning_once(
            #         "For memory-efficient computation, enable fused kernels via "
            #         "`actor_rollout_ref.model.use_fused_kernels=True`. "
            #         "The current `clone()` operation ensures correctness but increases memory usage."
            #     )
            if self.engine_config.entropy_from_logits_with_chunking:
                entropy = vocab_parallel_entropy_with_chunking(
                    logits.clone() if sc_topk_ids is not None else logits,
                    chunk_size=self.engine_config.entropy_from_logits_chunk_size,
                )
            else:
                entropy = vocab_parallel_entropy(logits.clone() if sc_topk_ids is not None else logits)

            ret["entropy"] = entropy
        else:
            logits_bak = logits

        # logits_processor_func return tensors with shape (1, total_nnz/cp_size)
        if distillation_use_topk:
            ret.update(logits_processor_func(student_logits=logits_bak, data=batch, data_format=data_format))
        if not distillation_only and sc_topk_ids is None:
            ret["log_probs"] = vocab_parallel_log_probs_from_logits(logits_bak, label)

        return ret

    def forward_step(
        self, batch_iter: Iterator[TensorDict], model, logits_processor_func, postprocess_micro_batch_func
    ):
        batch: TensorDict = next(batch_iter)

        batch = batch.to(get_device_id())
        use_fused_kernels = tu.get_non_tensor_data(
            batch, key="use_fused_kernels", default=self.engine_config.use_fused_kernels
        )
        if bool(use_fused_kernels) != bool(self.engine_config.use_fused_kernels):
            raise RuntimeError(
                "Per-batch use_fused_kernels must match the Megatron engine setting because fused forward is "
                "installed when the model is initialized."
            )
        calculate_entropy = tu.get_non_tensor_data(batch, key="calculate_entropy", default=False)
        calculate_sum_pi_squared = tu.get_non_tensor_data(batch, key="calculate_sum_pi_squared", default=False)
        distillation_use_topk = tu.get_non_tensor_data(batch, key="distillation_use_topk", default=False)
        distillation_only = tu.get_non_tensor_data(batch, key="distillation_only", default=False)
        pad_to_length_bucket = (
            self.engine_config.pad_to_length_bucket
            if self.engine_config.pad_to_length and self.engine_config.use_remove_padding
            else None
        )

        if pad_to_length_bucket is not None and distillation_use_topk:
            raise RuntimeError("pad_to_length is not supported with top-K distillation")
        if pad_to_length_bucket is not None and (
            self.enable_routing_replay or tu.get_non_tensor_data(batch, "logprob_decomposition_route", None) == "replay"
        ):
            raise RuntimeError("pad_to_length is not supported with router replay")

        if "sc_topk_ids" in batch and use_fused_kernels:
            raise ValueError("Score centering requires use_fused_kernels=False")
        if calculate_sum_pi_squared and use_fused_kernels:
            raise NotImplementedError(
                "calculate_sum_pi_squared=True is not supported with use_fused_kernels=True: "
                "fused kernels do not materialize the full logits tensor needed for Σπ²."
            )
        pad_mode = tu.get_non_tensor_data(batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        temperature = batch["temperature"]
        model_inputs = self.prepare_model_inputs(batch)
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        multi_modal_inputs = model_inputs["multi_modal_inputs"]
        local_cp_size = tu.get_non_tensor_data(data=batch, key="local_cp_size", default=None)
        if self.engine_config.dynamic_context_parallel and local_cp_size is None:
            raise RuntimeError("Dynamic CP micro-batch is missing local_cp_size")
        router_padding_mask = None
        if self.engine_config.dynamic_context_parallel:
            router_padding_mask = tu.get_non_tensor_data(data=batch, key=DCP_PADDING_MASK, default=None)
            if router_padding_mask is None:
                raise RuntimeError("Dynamic CP micro-batch is missing its router padding mask")
            router_padding_mask = router_padding_mask.to(input_ids.device, non_blocking=True).unsqueeze(0)
        loss_mask = model_inputs["loss_mask"]

        unwrapped_model = unwrap_model(model)
        cp_layout = self._get_context_parallel_layout(unwrapped_model)
        if hasattr(unwrapped_model, "vp_stage"):
            vp_rank = unwrapped_model.vp_stage
        else:
            vp_rank = 0

        if self.enable_routing_replay and RouterReplayHelper.is_replay_backward_action(
            self.tf_config, vp_rank, model=unwrapped_model
        ):
            set_model_router_replay_action(unwrapped_model, RouterReplayAction.REPLAY_FORWARD)

        has_route_controller = (
            self.enable_routing_replay
            or self.enable_routing_observation
            or getattr(self, "enable_diagnostic_replay", False)
        )
        if has_route_controller and (
            RouterReplayHelper.is_replay_forward_action(self.tf_config, vp_rank, model=unwrapped_model)
            or RouterReplayHelper.is_observe_action(self.tf_config, vp_rank, model=unwrapped_model)
        ):
            replay_cfg = self.engine_config.router_replay
            replay_locked = tu.get_non_tensor_data(batch, "replay_locked_old", False)
            apply_margin = tu.get_non_tensor_data(batch, "apply_replay_margin", False)
            layers_topk_idx = batch["r25_old_experts"] if replay_locked else model_inputs["routed_experts"]
            if layers_topk_idx is None:
                raise RuntimeError(
                    "router_replay REPLAY: micro_batch has no routed_experts. "
                    "R2 compute_log_prob must record and preserve routes before actor update."
                )
            if replay_cfg.mode == "R2" or replay_locked:
                # Old captured every real row, including the final token. Packing zero-pads
                # this mask alongside the IDs so alignment rows fall back to native routing.
                replay_mask = torch.ones_like(input_ids, dtype=torch.bool)
            else:
                layers_topk_idx = align_r3_router_replay_data(
                    layers_topk_idx,
                    input_ids,
                    hf_config=self.model_config.hf_config,
                    tf_config=self.tf_config,
                )
                replay_mask = build_r3_replay_mask(input_ids, batch["response_mask"])
            set_router_replay_data(
                layers_topk_idx,
                attention_mask,
                self.tf_config,
                vp_rank,
                replay_mask=replay_mask,
                local_cp_size=local_cp_size,
                model=unwrapped_model,
                layers_topk_probs=model_inputs.get("old_router_probs"),
                native_layers_topk_idx=model_inputs.get("old_native_experts"),
                rollout_layer_indices=self._rollout_layer_indices,
                replay_margin=replay_cfg.margin if apply_margin else None,
                record_selected=apply_margin and tu.get_non_tensor_data(batch, "record_r2_routes", False),
            )

        # This function is called once for every scheduled original forward
        # microbatch.  Keep collection off between calls so checkpointed
        # activation recomputation during backward cannot append a duplicate
        # regret tensor.
        if getattr(self, "_pipeline_regret_exchange_active", False):
            RouterReplay.set_regret_collection_enabled(True)

        if pad_mode == DatasetPadMode.NO_PADDING:
            label = input_ids.clone()
        else:
            raise NotImplementedError(f"Pad mode {pad_mode} is not supported for megatron engine")

        if use_fused_kernels:
            temperature_value = _resolve_fused_temperature(temperature)

        if use_fused_kernels:
            from verl.models.mcore import get_mcore_forward_fused_model_engine_fn

            fused_forward_fn = get_mcore_forward_fused_model_engine_fn(self.model_config.hf_config)
            output = fused_forward_fn(
                model=model,
                input_ids=input_ids,
                labels=label,
                multi_modal_inputs=multi_modal_inputs,
                temperature=temperature_value,
                calculate_entropy=calculate_entropy,
                pad_token_id=self.model_config.tokenizer.pad_token_id,
                cp_layout=cp_layout,
                local_cp_size=local_cp_size,
                router_padding_mask=router_padding_mask,
                pad_to_length_bucket=pad_to_length_bucket,
                position_ids=batch.get("position_ids", None),
            )
        else:
            if not isinstance(temperature, torch.Tensor):
                temperature = torch.tensor([temperature] * input_ids.shape[0], device=input_ids.device)

            temperature = temperature.to(torch.float32)
            assert temperature.shape[0] == input_ids.shape[0]
            temperature = verl_F.expand_as_nested(temperature, input_ids)  # (bsz, j1)
            from verl.models.mcore import get_mcore_engine_forward_fn

            forward_fn = get_mcore_engine_forward_fn(self.model_config.hf_config)
            data_format = "thd" if self.engine_config.use_remove_padding else "bshd"

            logits_processor = partial(
                self._lm_head_logits_processor,
                calculate_sum_pi_squared=calculate_sum_pi_squared,
                calculate_entropy=calculate_entropy,
                distillation_use_topk=distillation_use_topk,
                distillation_only=distillation_only,
                logits_processor_func=logits_processor_func,
                batch=batch,
                data_format=data_format,
            )

            response_attention_mask = None
            if attention_mask is not None and not loss_mask.is_nested:
                response_attention_mask = attention_mask[:, -loss_mask.shape[-1] :]
            logits_processor_args = {
                "label": label,
                "temperature": temperature,
                "loss_mask": loss_mask,
                "response_attention_mask": response_attention_mask,
            }

            if "sc_topk_ids" in batch:
                logits_processor_args["sc_topk_ids"] = batch["sc_topk_ids"]
                logits_processor_args["sc_topk_logprobs"] = batch["sc_topk_logprobs"]

            mtp_loss_normalization_factor = None
            if (
                self.model_config.mtp.enable
                and self.model_config.mtp.enable_train
                and self.tf_config.calculate_per_token_loss
            ):
                batch_num_tokens = tu.get_non_tensor_data(batch, key="batch_num_tokens", default=0)
                routed_num_tokens = tu.get_non_tensor_data(batch, key="routed_num_tokens", default=0)
                if batch_num_tokens > 0:
                    mtp_loss_normalization_factor = routed_num_tokens / batch_num_tokens

            output = forward_fn(
                model,
                input_ids,
                multi_modal_inputs,
                logits_processor=logits_processor,
                logits_processor_args=logits_processor_args,
                vision_model=hasattr(self.model_config.hf_config, "vision_config"),
                pad_token_id=self.model_config.tokenizer.pad_token_id,
                data_format=data_format,
                mtp_enable_train=self.model_config.mtp.enable and self.model_config.mtp.enable_train,
                local_cp_size=local_cp_size,
                router_padding_mask=router_padding_mask,
                mtp_loss_normalization_factor=mtp_loss_normalization_factor,
                forced_max_seqlen=tu.get_non_tensor_data(data=batch, key="forced_max_seqlen", default=None),
                pad_to_length_bucket=pad_to_length_bucket,
                cp_layout=cp_layout,
                position_ids=batch.get("position_ids", None),
            )

        if getattr(self, "_pipeline_regret_exchange_active", False):
            if self.enable_routing_reweight:
                routers = [router for _, router in iter_model_routers(unwrapped_model)]
                if any(len(router._token_regret_calls) != 1 for router in routers):
                    raise RuntimeError("Routing reweight must collect one signal per forwarded MoE layer")
                if routers:
                    local = torch.stack([router._token_regret_calls.pop() for router in routers]).sum(0)
                    local = (
                        restore_router_token_values(local[:, None], input_ids, self.tf_config, local_cp_size)
                        .values()
                        .squeeze(-1)
                    )
                else:
                    local = torch.zeros(input_ids.values().numel(), device=input_ids.device, dtype=torch.float32)
                local = self._accumulate_routing_vp_signal(local, vp_rank)
                if local is not None:
                    self._exchange_pipeline_token_regret(input_ids, local_regret=local)
            else:
                self._exchange_pipeline_token_regret(input_ids, local_cp_size=local_cp_size)
            # The original forward for this microbatch has completed.  Disable
            # collection before Megatron can invoke activation recomputation in
            # backward; a recompute has no corresponding PPO loss and must not
            # append stale regret tensors to the next microbatch's queue.
            RouterReplay.set_regret_collection_enabled(False)

        # Router replay: record routing decisions for R2 mode
        if tu.get_non_tensor_data(batch, key="record_r2_routes", default=False) or getattr(
            self, "_native_baseline_active", False
        ):
            merge_router_topk_indices(
                attention_mask,
                input_ids,
                self.mini_layer_topk_idx_list,
                self.tf_config,
                vp_rank,
                local_cp_size=local_cp_size,
                model=unwrapped_model,
                retain=getattr(self, "_retain_router_maps", True),
            )
        if getattr(self, "_collect_rspo_reference_active", False):
            merge_router_topk_probs(
                input_ids,
                self.mini_layer_topk_prob_list,
                self.tf_config,
                vp_rank,
                local_cp_size=local_cp_size,
                model=unwrapped_model,
                retain=getattr(self, "_retain_router_maps", True),
                extra_features=int(self.enable_routing_reweight),
            )

        # Router replay: switch to backward replay mode for next backward pass
        if self.enable_routing_replay and RouterReplayHelper.is_replay_forward_action(
            self.tf_config, vp_rank, model=unwrapped_model
        ):
            set_model_router_replay_action(unwrapped_model, RouterReplayAction.REPLAY_BACKWARD)

        return output, partial(postprocess_micro_batch_func, data=batch, local_cp_size=local_cp_size)

    def postprocess_micro_batch_func(
        self, output, data: TensorDict, forward_only: bool, loss_function, local_cp_size=None
    ):
        # For memory efficiency
        # We move calculation of entropy to compute_log_probs, forward_only == True
        device = data["input_ids"].device
        model_output = self.prepare_model_outputs(output, data)
        routing_signal_enabled = (
            self.enable_rspo
            or self.enable_regret_is
            or self.enable_token_dropout
            or self.enable_pinew_piold_drift
            or self.enable_routing_reweight
        )
        token_dropout_drop_ratio: float | None = None
        shift_signals = {}
        if routing_signal_enabled and loss_function is not None and mpu.is_pipeline_last_stage(ignore_virtual=True):
            token_regret = self._pop_pipeline_token_regret()
            if token_regret is None:
                raise RuntimeError(
                    "RSPO / routing-regret IS / token dropout was enabled but no per-token signal was collected. "
                    "Ensure rollout routing capture is enabled and the batch carries routed_experts."
                )
            input_ids = data["input_ids"]
            if not input_ids.is_nested or token_regret.numel() != input_ids.values().numel():
                raise RuntimeError(
                    "Routing-regret packed-token layout does not match input_ids: "
                    f"regret={token_regret.numel()}, "
                    f"input_ids={input_ids.values().numel() if input_ids.is_nested else 'not nested'}"
                )
            full_regret = torch.nested.nested_tensor_from_jagged(token_regret, offsets=input_ids.offsets())
            response_mask = data["response_mask"]
            if not response_mask.is_nested:
                # DataProto keeps responses right-padded. Attention includes tool observations,
                # which occupy token positions even though the policy loss masks them out.
                response_attention = data["attention_mask"][:, data["prompts"].shape[1] :].bool()
                lengths = response_attention.sum(dim=1)
                offsets = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
                response_mask = torch.nested.nested_tensor_from_jagged(response_mask[response_attention], offsets)
            response_regret = response_from_nested(full_regret, response_mask)
            if self.enable_routing_reweight:
                cached = data.get("routing_system_delta")
                if cached is None or not cached.is_nested or not torch.equal(cached.offsets(), input_ids.offsets()):
                    raise RuntimeError("Missing or misaligned frozen routing_system_delta from old-logprob pass")
                system = response_from_nested(cached, response_mask)
                policy_values = response_regret.values().float() / self._get_num_moe_layers()
                total, raw, weight = compute_routing_reweight(system.values(), policy_values, self.routing_reweight)
                offsets = response_regret.offsets()
                for key, value in (
                    ("router_shift_weights", weight),
                    ("router_shift_raw_ratio", raw),
                    ("routing_shift_severity", total),
                ):
                    model_output[key] = torch.nested.nested_tensor_from_jagged(value, offsets=offsets)
                mask = response_mask.values().bool()
                if mask.shape != total.shape:
                    raise RuntimeError("Routing weights must match response-token mask shape")
                for name, delta, gamma in (
                    ("system", system.values(), torch.exp(-self.routing_reweight.system_alpha * system.values())),
                    ("policy", policy_values, torch.exp(-self.routing_reweight.policy_beta * policy_values)),
                    ("combined", total, raw),
                ):
                    shift_signals[name] = (delta, torch.nan_to_num(gamma, nan=1.0, posinf=1.0, neginf=0.0))
            if self.enable_pinew_piold_drift:
                # Logging-only router drift between π_new (this update forward)
                # and π_old (the frozen compute_log_prob pass) on the old
                # activated experts: Δ = mean over MoE layers of the Eq. (5)
                # deviation, γ = exp(-Δ).  Never feeds a weight back into the
                # loss.
                num_moe_layers = self._get_num_moe_layers()
                flat_regret = response_regret.values() if response_regret.is_nested else response_regret
                delta = (flat_regret.float() / num_moe_layers).detach()
                mask = response_mask.values().bool()
                if mask.shape != delta.shape:
                    raise RuntimeError("Policy router drift must match response-token mask shape")
                shift_signals["policy"] = (delta, torch.exp(-delta))
            if self.enable_rspo or self.enable_token_dropout or self.enable_regret_is:
                if self.enable_rspo:
                    num_moe_layers = self._get_num_moe_layers()
                    router_shift_delta, raw_ratio, weight = compute_rspo_weights(
                        response_regret,
                        num_moe_layers,
                        self.engine_config.router_replay.rspo_gamma_min,
                    )
                    model_output["router_shift_weights"] = weight
                    model_output["router_shift_raw_ratio"] = raw_ratio
                    model_output["routing_shift_severity"] = router_shift_delta
                elif self.enable_token_dropout:
                    # The collected signal is a per-token layer-mismatch count.
                    # A token is dropped only when the mismatching fraction of all
                    # MoE layers exceeds the configured ratio — on deep all-MoE
                    # models the strict "any layer mismatch drops the token"
                    # criterion (ratio 0) drops nearly every token.  Sentinel rows
                    # carry signal 0 and are always kept, and the count is finite
                    # by construction, so no nan/clamp guards are needed.
                    num_moe_layers = self._get_num_moe_layers()
                    max_mismatch_layers = (
                        self.engine_config.router_replay.token_dropout_max_layer_mismatch_ratio * num_moe_layers
                    )
                    weight = (response_regret <= max_mismatch_layers).float()
                else:
                    min_weight = self.engine_config.router_replay.regret_is_min_weight
                    weight = torch.exp(-self.engine_config.router_replay.regret_is_lambda * response_regret)
                    # The router patch replaces invalid logit gaps with zero.  Keep a
                    # final guard here as PP transport and nested-tensor conversion are
                    # separate from that collection path; REIS must never turn one bad
                    # diagnostic value into an all-NaN actor update.
                    weight = torch.nan_to_num(weight, nan=1.0, posinf=1.0, neginf=0.0)
                    weight = weight.clamp_min(min_weight)
                if not self.enable_rspo:
                    model_output["routing_regret_weights"] = weight.detach()
                    # Raw severity (REIS: cross-layer summed |logit gap|; token dropout:
                    # mismatch layer count) for shift-vs-IR diagnostics in the loss.
                    model_output["routing_shift_severity"] = response_regret.detach()
            if self.enable_token_dropout:
                # Fraction of response tokens dropped by the layer-mismatch
                # ratio threshold, plus the mean per-token mismatching-layer
                # fraction for threshold tuning.  ``response_regret`` is
                # response-only; sentinel tokens stay at signal 0 and
                # correctly count as kept.
                token_dropout_drop_ratio = float((response_regret > max_mismatch_layers).float().mean().detach())
                token_dropout_mean_layer_mismatch_ratio = float((response_regret / num_moe_layers).mean().detach())

        if loss_function is not None:
            # TODO(baiyan): How to support hybrid context parallel with dp_group,
            # now the dp_group is not used, so just leave it as is, but what if we need to use it?
            loss, metrics = loss_function(model_output=model_output, data=data, dp_group=self.get_data_parallel_group())
            # scale loss by num_micro_batch because megatron will scale loss
            # by n_micro_batch inside pp schedule
            if shift_signals:
                metrics.update(_router_shift_metrics(shift_signals, mask))
            scaled_loss = loss * data["num_micro_batch"]
            if token_dropout_drop_ratio is not None:
                metrics["actor/token_dropout/drop_ratio"] = Metric(
                    value=token_dropout_drop_ratio, aggregation=AggregationType.MEAN
                )
                metrics["actor/token_dropout/mean_layer_mismatch_ratio"] = Metric(
                    value=token_dropout_mean_layer_mismatch_ratio, aggregation=AggregationType.MEAN
                )
        else:
            assert forward_only, "forward_only must be True when loss_function is None"
            loss = torch.tensor(1.0, device=device)
            scaled_loss = loss
            metrics = {}
        output = {"loss": loss.detach().item(), "metrics": metrics}
        if forward_only or not self.engine_config.dynamic_context_parallel:
            # Detach before this reaches Megatron's forward_data_store; see detach_tree.
            output["model_output"] = detach_tree(model_output)
        elif tu.get_non_tensor_data(data, "r3_preupdate", False):
            # DCP otherwise discards training outputs. Gather only the observed-token scores.
            output["model_output"] = detach_tree({"log_probs": model_output["log_probs"]})
        if self.engine_config.dynamic_context_parallel:
            output[DCP_SAMPLE_IDS] = tu.get_non_tensor_data(data, key=DCP_SAMPLE_IDS, default=None)
            output[DCP_GROUP_LEADER] = tu.get_non_tensor_data(data, key=DCP_GROUP_LEADER, default=False)

        # calculate_per_token_loss=True (auto-enabled by Megatron-Bridge at CP>1) puts
        # Megatron in its per-token regime: loss_func must return (loss_sum, num_tokens,
        # output), and finalize_model_grads divides every gradient by the accumulated
        # total_num_tokens. That division is what cancels the MoE router's pre-multiplication
        # of the aux/z loss by num_tokens; a 2-tuple leaves total_num_tokens=0, so the factor
        # is never cancelled (the ~1e4 grad_norm blow-up at CP>1).
        if self.tf_config is not None and self.tf_config.calculate_per_token_loss and loss_function is not None:
            # The static BSHD path does not pass a router padding mask, so the MoE router
            # normalizes aux/z loss by B*S while gradients are divided by real tokens.
            if not self.engine_config.use_remove_padding:
                raise ValueError(
                    "calculate_per_token_loss=True requires use_remove_padding=True. "
                    "verl does not pass a padding_mask to the MoE router, so in BSHD it "
                    "normalizes the aux/z loss by the padding-inclusive token count (B*S) "
                    "while gradients are divided by the real token count. Use THD "
                    "(use_remove_padding=True) or disable CP."
                )
            if self.engine_config.dynamic_context_parallel:
                local_num_tokens = tu.get_non_tensor_data(data, key=DCP_LOCAL_NUM_TOKENS, default=None)
                if local_num_tokens is None:
                    raise ValueError("Dynamic CP micro-batch is missing its local token count")
                local_num_tokens = torch.as_tensor(local_num_tokens, device=device, dtype=torch.int)
            else:
                # Static CP replicas contain the same real tokens, so report one CP share.
                cp_size = self.engine_config.context_parallel_size
                local_num_tokens = (self._routed_num_tokens(data) // cp_size).to(torch.int)
            # n_i is the global routed-token count (all-reduced in forward_backward_batch);
            # scaling loss by the same value makes Sum(L_i)/Sum(n_i) recover the loss. Falls
            # back to local counts when not plumbed (single-rank / tests).
            routed_num_tokens = tu.get_non_tensor_data(data, key="routed_num_tokens", default=None)
            if routed_num_tokens is None:
                routed_num_tokens = self._routed_num_tokens(data)
            dp_size = tu.get_non_tensor_data(data, key="dp_size", default=1)
            local_sum = loss * routed_num_tokens / dp_size
            return local_sum, local_num_tokens, output

        # return loss and stats
        return scaled_loss, output


@EngineRegistry.register(model_type="value_model", backend="megatron")
class MegatronEngineWithValueHead(MegatronEngineWithLMHead):
    # for value head
    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        batch: TensorDict = next(batch_iter)
        batch = batch.to(get_device_id())
        model_inputs = self.prepare_model_inputs(batch)
        input_ids = model_inputs["input_ids"]
        multi_modal_inputs = model_inputs["multi_modal_inputs"]
        cp_layout = self._get_context_parallel_layout(unwrap_model(model))

        from verl.models.mcore import get_mcore_engine_forward_fn

        forward_fn = get_mcore_engine_forward_fn(self.model_config.hf_config)

        output = forward_fn(
            model,
            input_ids,
            multi_modal_inputs,
            value_model=True,
            vision_model=hasattr(self.model_config.hf_config, "vision_config"),
            pad_token_id=self.model_config.tokenizer.pad_token_id,
            data_format="thd" if self.engine_config.use_remove_padding else "bshd",
            forced_max_seqlen=tu.get_non_tensor_data(data=batch, key="forced_max_seqlen", default=None),
            pad_to_length_bucket=(
                self.engine_config.pad_to_length_bucket
                if self.engine_config.pad_to_length and self.engine_config.use_remove_padding
                else None
            ),
            cp_layout=cp_layout,
            position_ids=batch.get("position_ids", None),
        )

        return output, partial(postprocess_micro_batch_func, data=batch)

    def prepare_model_outputs(self, output: dict | torch.Tensor, data: TensorDict):
        return {"values": output}
