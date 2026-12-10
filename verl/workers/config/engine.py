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

import logging
import math
import os
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

from verl.base_config import BaseConfig
from verl.trainer.config import CheckpointConfig

from ...utils.profiler import ProfilerConfig
from .model import HFModelConfig
from .optimizer import OptimizerConfig

__all__ = [
    "FSDPEngineConfig",
    "McoreEngineConfig",
    "TrainingWorkerConfig",
    "TorchtitanEngineConfig",
    "VeOmniEngineConfig",
    "AutomodelEngineConfig",
    "EngineConfig",
    "EngineRouterReplayConfig",
    "QATEngineConfig",
]


logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@dataclass
class RoutingReweightConfig(BaseConfig):
    """Detached response-token routing correction; independent of replay routing."""

    enabled: bool = False
    mode: str = "none"
    system_alpha: float = 1.0
    policy_beta: float = 1.0
    policy_anchor: str = "megatron_old"
    gamma_min: Optional[float] = None

    @property
    def active(self):
        return self.enabled and self.mode != "none"

    def __post_init__(self):
        if self.mode not in {"none", "system", "policy", "combined"}:
            raise ValueError(f"Invalid routing_reweight.mode: {self.mode}")
        if self.policy_anchor not in {"megatron_old", "rollout"}:
            raise ValueError(f"Invalid routing_reweight.policy_anchor: {self.policy_anchor}")
        for name in ("system_alpha", "policy_beta"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"routing_reweight.{name} must be finite and nonnegative")
        if self.gamma_min is not None and not 0 < self.gamma_min <= 1:
            raise ValueError("routing_reweight.gamma_min must be in (0, 1] or None")


# TODO: rename to RouterReplayConfig after removing the legacy implementation
@dataclass
class EngineRouterReplayConfig(BaseConfig):
    """Configuration for router replay in MoE models.

    This configuration controls the routing behavior for Mixture of Experts (MoE) models,
    allowing for deterministic training through route recording and replay.

    Args:
        mode (str): Router replay mode. Options: 'disabled', 'R2', 'R2.5', 'R3'.
            - 'disabled': No router replay functionality
            - 'R2': Use Router Replay routing strategy
            - 'R2.5': Favor rollout experts during top-k selection, optionally locking old choices.
            - 'R3': Use Rollout Router Replay routing strategy
        record_file (Optional[str]): File path to save recorded routing decisions.
            Required when mode is 'record', 'R2', or 'R3'.
        replay_file (Optional[str]): File path to load recorded routing decisions for replay.
            Required when mode is 'replay'.
        drift_metric (bool): When True, compute vLLM↔Megatron route drift
            stats. With ``mode='disabled'`` this is observe-only: Megatron
            keeps native routes while comparing them with rollout routes.
            Logs ``routing_drift/*`` (aggregate), ``routing_drift_numeric/*``
            (rollout↔Actor at identical weights, from the old-logprob pass)
            and ``routing_drift_policy/*`` (π_old↔π_new native routing, R3/
            observe mode with old-logprob recompute only).
        router_logit_metrics (bool): Also collect margins, logit standard deviation,
            and gate-mass regret when drift_metric is enabled. Defaults to False.
        rspo_enabled (bool): Enable Router-Shift Policy Optimization. RSPO
            caches old-policy probabilities on Megatron-old native experts,
            computes the detached per-token router-shift ratio from Eq. (5-9),
            and injects it into the policy importance ratio before clipping.
        rspo_gamma_min (float): Lower-bound floor for the detached router-shift
            ratio. The paper uses 0.8 for all experiments.
        regret_is_enabled (bool): Apply token-level PPO reweighting from the
            absolute, cross-layer unnormalized routing regret. With PP > 1,
            every stage sends its local sum to the final stage before loss.
        regret_is_lambda (float): Lambda in ``exp(-lambda * abs(regret))``.
        regret_is_min_weight (float): Lower bound applied to the token weight.
        token_dropout_enabled (bool): Drop (weight 0) response tokens whose
            top-k expert set mismatches the rollout routing on a sufficient
            fraction of MoE layers. Hard-threshold counterpart of
            ``regret_is_enabled``; the two are mutually exclusive because they
            share the same per-token signal collection and PP transport
            pipeline.
        token_dropout_max_layer_mismatch_ratio (float): A response token is
            dropped only when the fraction of MoE layers whose top-k expert
            set mismatches the rollout routing exceeds this ratio (of all MoE
            layers). 0.0 restores the strict "any mismatching layer drops the
            token" behavior; on deep all-MoE models (e.g. 48 layers) that
            criterion drops nearly every token, so values around 0.3-0.5 are
            the practical range.
        pinew_piold_drift_enabled (bool): Log the router drift between the
            updating policy (π_new) and the frozen old policy (π_old) without
            touching the loss. For every response token, computes the mean
            absolute log-probability difference between the current and the
            old router on the old activated top-k experts (Eq. 5), averaged
            over MoE layers (Δ, Eq. 6), and γ = exp(-Δ) (Eq. 7). Requires the
            same batch payloads as RSPO: old routing indices (``router_replay.mode='R2'``
            or ``rollout.enable_rollout_routing_replay=true``) and recomputed
            old log probabilities (no rollout-correction bypass mode). Shares
            RSPO's per-token signal path, so it may run alongside
            ``rspo_enabled`` (identical signal) but is mutually exclusive with
            ``regret_is_enabled`` and ``token_dropout_enabled``, which collect
            a different signal through the same queue.
    """

    routing_reweight: RoutingReweightConfig = field(default_factory=RoutingReweightConfig)
    mode: str = "disabled"
    margin: float = 0.1
    lock_old: bool = False
    # Zero-based HF logical layers; null means complement, both null means full R3.
    rollout_layers: Optional[list[int]] = None
    naive_layers: Optional[list[int]] = None
    record_file: Optional[str] = None
    replay_file: Optional[str] = None
    drift_metric: bool = False
    router_logit_metrics: bool = False
    # V1 pre-update native/replay log-probability diagnostics. Zero disables collection.
    logprob_decomposition_interval: int = 0
    rspo_enabled: bool = False
    rspo_gamma_min: float = 0.8
    regret_is_enabled: bool = False
    regret_is_lambda: float = 0.01
    regret_is_min_weight: float = 0.05
    token_dropout_enabled: bool = False
    token_dropout_max_layer_mismatch_ratio: float = 0.0
    pinew_piold_drift_enabled: bool = False

    def __post_init__(self):
        """Validate router replay configuration."""
        if isinstance(self.routing_reweight, dict):
            object.__setattr__(self, "routing_reweight", RoutingReweightConfig(**self.routing_reweight))
        if self.routing_reweight.active:
            if self.mode == "R2":
                raise ValueError("routing_reweight requires rollout routes: use disabled/observe or R3, not R2")
            if any(
                (self.rspo_enabled, self.regret_is_enabled, self.token_dropout_enabled, self.pinew_piold_drift_enabled)
            ):
                raise ValueError("routing_reweight and legacy routing corrections are mutually exclusive")
        if self.rollout_layers is not None or self.naive_layers is not None:
            if self.mode != "R3":
                raise ValueError("Layer-selective replay requires R3")
            if self.logprob_decomposition_interval:
                raise ValueError("logprob decomposition does not support layer-selective R3")
            if any(
                (self.routing_reweight.active, self.rspo_enabled, self.regret_is_enabled, self.token_dropout_enabled)
            ):
                raise ValueError("Layer-selective R3 does not support routing loss corrections")
        if self.mode == "R2.5":
            if not math.isfinite(self.margin) or self.margin < 0:
                raise ValueError("R2.5 margin must be finite and nonnegative")
            if self.lock_old and any(
                (
                    self.routing_reweight.active,
                    self.rspo_enabled,
                    self.regret_is_enabled,
                    self.token_dropout_enabled,
                    self.pinew_piold_drift_enabled,
                )
            ):
                raise ValueError("Locked R2.5 stores selected routes instead of native routing correction anchors")
        valid_modes = ["disabled", "R2", "R2.5", "R3"]
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid router_replay mode: {self.mode}. Must be one of {valid_modes}")
        if self.logprob_decomposition_interval < 0:
            raise ValueError("router_replay.logprob_decomposition_interval must be nonnegative")
        if self.logprob_decomposition_interval and self.mode == "R2":
            raise ValueError("logprob decomposition does not support R2")
        enabled_token_signals = sum((self.rspo_enabled, self.regret_is_enabled, self.token_dropout_enabled))
        if enabled_token_signals > 1:
            raise ValueError(
                "router_replay.rspo_enabled, regret_is_enabled, and token_dropout_enabled are mutually exclusive: "
                "they share one per-token signal and pipeline-parallel transport path."
            )
        if not 0.0 < self.rspo_gamma_min <= 1.0:
            raise ValueError(f"router_replay.rspo_gamma_min must be within (0.0, 1.0], got {self.rspo_gamma_min}.")
        if not 0.0 <= self.token_dropout_max_layer_mismatch_ratio <= 1.0:
            raise ValueError(
                "router_replay.token_dropout_max_layer_mismatch_ratio must be within [0.0, 1.0], got "
                f"{self.token_dropout_max_layer_mismatch_ratio}."
            )
        # The π_new-vs-π_old drift signal is RSPO's signal (Eq. 5), so it may
        # run alongside rspo_enabled; regret_is and token_dropout push a
        # different signal onto the same per-token queue and cannot share it.
        if self.pinew_piold_drift_enabled and (self.regret_is_enabled or self.token_dropout_enabled):
            raise ValueError(
                "router_replay.pinew_piold_drift_enabled is mutually exclusive with regret_is_enabled and "
                "token_dropout_enabled: they share one per-token signal and pipeline-parallel transport path."
            )


@dataclass
class EngineConfig(BaseConfig):
    _mutable_fields = BaseConfig._mutable_fields | {
        "use_dynamic_bsz",
        "max_token_len_per_gpu",
        "micro_batch_size_per_gpu",
        "infer_max_token_len_per_gpu",
        "infer_micro_batch_size_per_gpu",
        "use_fused_kernels",
        "use_remove_padding",
        "forward_only",
        "param_offload",
    }
    # whether to offload param
    param_offload: bool = False
    # whether to offload optimizer
    optimizer_offload: bool = False
    # whether the engine is forward only (e.g., ref policy)
    forward_only: bool = False
    # the strategy (backend)
    strategy: str = None
    # model dtype
    dtype: str = "bfloat16"  # ["bfloat16", "float16"]
    # whether to use dynamic bsz
    use_dynamic_bsz: bool = True
    # for training
    max_token_len_per_gpu: int = None
    micro_batch_size_per_gpu: int = None
    # for inference
    infer_max_token_len_per_gpu: int = None
    infer_micro_batch_size_per_gpu: int = None
    # whether use fuse lm head kernel
    use_fused_kernels: bool = False
    # TODO (this may conflict with the one in model config)
    use_remove_padding: bool = True

    seed: int = 42

    full_determinism: bool = False
    router_replay: EngineRouterReplayConfig = field(default_factory=EngineRouterReplayConfig)

    def __post_init__(self):
        pass
        # TODO: turn on this check after we reorg config
        # if self.use_dynamic_bsz:
        #     assert self.max_token_len_per_gpu is not None
        # else:
        #     assert self.micro_batch_size_per_gpu is not None


@dataclass
class QATEngineConfig(BaseConfig):
    """Configuration for QAT (Quantization-Aware Training) within an engine.

    Args:
        enable (bool): Whether to enable QAT, default False
        mode (str): Quantization mode, "w4a16" or "w4a4", default "w4a16"
        group_size (int): Group size for blockwise quantization, default 16
        ignore_patterns (list[str]): Module name patterns to exclude from quantization
        activation_observer (str): Observer strategy for activation global_scale (W4A4 only)
        quantization_config_path (Optional[str]): Path to quantization config JSON for vLLM
    """

    enable: bool = False
    mode: str = "w4a16"
    group_size: int = 16
    ignore_patterns: list[str] = field(default_factory=lambda: ["lm_head", "embed_tokens", "re:.*mlp.gate$"])
    activation_observer: str = "static_minmax"
    quantization_config_path: Optional[str] = None


@dataclass
class McoreEngineConfig(EngineConfig):
    """Configuration for Megatron parallelism.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        param_offload (bool): Whether to offload parameters to CPU and release gradient buffers while inactive.
        optimizer_offload (bool): Whether to offload optimizer states to CPU.
        tensor_model_parallel_size (int): Tensor model parallel size.
        expert_model_parallel_size (int): Expert model parallel size for MoE models.
        expert_tensor_parallel_size (Optional[int]): Expert tensor parallel size for MoE models.
        pipeline_model_parallel_size (int): Pipeline model parallel size.
        virtual_pipeline_model_parallel_size (Optional[int]): Virtual pipeline model parallel size
            for interleaved scheduling.
        context_parallel_size (int): Context parallel size for long sequences.
        dynamic_context_parallel (bool): Whether to enable dynamic context parallel scheduling.
        max_seqlen_per_dp_cp_rank (Optional[int]): Maximum sequence length per DPxCP rank.
        sequence_parallel (bool): Whether to enable sequence parallelism.
        use_distributed_optimizer (bool): Whether to use distributed optimizer.
        use_dist_checkpointing (bool): Whether to use distributed checkpointing.
        dist_checkpointing_path (Optional[str]): Path for distributed checkpointing.
        dist_ckpt_optim_fully_reshardable (bool): Use fully reshardable optimizer checkpoints.
        distrib_optim_fully_reshardable_mem_efficient (bool): Use memory-efficient fully reshardable format.
        seed (int): Random seed for reproducibility.
        override_ddp_config (dict[str, Any]): Override configuration for DDP.
        override_transformer_config (dict[str, Any]): Override configuration for transformer.
        use_mbridge (bool): Whether to enable bridge-based Megatron model construction.
        use_megatron_fsdp (bool): Whether to use Megatron-FSDP (Zero-3 sharding).
        pad_to_length (bool): Whether to round every packed micro-batch up to a bucket-aligned length.
        pad_to_length_bucket (int): Padding granularity on the global packed sequence.
        dtype (str): Mixed precision training param dtype, default "bfloat16"
        parameter_metrics_interval (int): Optimizer updates between full per-module
            parameter/gradient/update measurements. Zero disables collection.
        parameter_metrics_include (list[str]): Module globs for parameter metrics; empty disables this family.
        gradient_metrics_include (list[str]): Independent module globs for pre-clip gradient metrics.
        update_metrics_include (list[str]): Independent module globs for actual update snapshots/metrics.
        parameter_metrics_chunk_size (int): Maximum elements in metric reduction/CPU delta chunks.
        hidden_state_metrics_interval (int): Optimizer updates between module-output measurements; zero disables.
        hidden_state_metrics_include (list[str]): Independent module globs for primary output statistics.
    """

    # sequence_parallel is not listed as a frozen field for auto-correction purpose
    _mutable_fields = EngineConfig._mutable_fields | {"sequence_parallel"}
    # mcore parallelism
    tensor_model_parallel_size: int = 1
    expert_model_parallel_size: int = 1
    expert_tensor_parallel_size: Optional[int] = None
    pipeline_model_parallel_size: int = 1
    virtual_pipeline_model_parallel_size: Optional[int] = None
    context_parallel_size: int = 1
    dynamic_context_parallel: bool = False
    entropy_from_logits_with_chunking: bool = False
    entropy_from_logits_chunk_size: int = 2048
    max_seqlen_per_dp_cp_rank: Optional[int] = None
    sequence_parallel: bool = True
    use_distributed_optimizer: bool = True
    pad_bshd_to_minibatch_max: bool = True
    pad_to_length: bool = False
    pad_to_length_bucket: int = 512
    use_dist_checkpointing: bool = False
    dist_checkpointing_path: Optional[str] = None
    dist_checkpointing_prefix: str = ""
    dist_ckpt_optim_fully_reshardable: bool = False
    distrib_optim_fully_reshardable_mem_efficient: bool = False
    override_ddp_config: dict[str, Any] = field(default_factory=dict)
    override_transformer_config: dict[str, Any] = field(default_factory=dict)
    override_mcore_model_config: dict[str, Any] = field(default_factory=dict)
    use_mbridge: bool = True
    use_megatron_fsdp: bool = False
    parameter_metrics_interval: int = 0
    parameter_metrics_include: list[str] = field(default_factory=lambda: ["*.mlp", "*.mlp.*"])
    gradient_metrics_include: list[str] = field(default_factory=lambda: ["*.mlp", "*.mlp.*"])
    update_metrics_include: list[str] = field(default_factory=lambda: ["*.mlp", "*.mlp.*"])
    parameter_metrics_chunk_size: int = 1048576
    hidden_state_metrics_interval: int = 0
    hidden_state_metrics_include: list[str] = field(default_factory=lambda: ["*.mlp"])
    strategy: str = "megatron"
    qat: QATEngineConfig = field(default_factory=QATEngineConfig)

    def __post_init__(self) -> None:
        """Validate Megatron topology and diagnostic collection settings."""
        super().__post_init__()
        for name in ("parameter_metrics_interval", "hidden_state_metrics_interval"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if (
            not isinstance(self.parameter_metrics_chunk_size, int)
            or isinstance(self.parameter_metrics_chunk_size, bool)
            or self.parameter_metrics_chunk_size <= 0
        ):
            raise ValueError("parameter_metrics_chunk_size must be a positive integer")
        if self.parameter_metrics_interval and self.use_megatron_fsdp:
            raise ValueError("parameter metrics currently require standard Megatron DDP, not Megatron-FSDP")
        for name in (
            "parameter_metrics_include",
            "gradient_metrics_include",
            "update_metrics_include",
            "hidden_state_metrics_include",
        ):
            patterns = getattr(self, name)
            if (
                not isinstance(patterns, Sequence)
                or isinstance(patterns, str)
                or not all(isinstance(pattern, str) and pattern.strip() for pattern in patterns)
            ):
                raise ValueError(f"{name} must be a list of nonempty module-name glob patterns")
        assert self.strategy == "megatron"
        assert self.dtype in ["bfloat16", "float16"], f"dtype {self.dtype} not supported"
        if self.dynamic_context_parallel and (
            not isinstance(self.max_seqlen_per_dp_cp_rank, int)
            or isinstance(self.max_seqlen_per_dp_cp_rank, bool)
            or self.max_seqlen_per_dp_cp_rank <= 0
        ):
            raise ValueError(
                "max_seqlen_per_dp_cp_rank must be a positive integer when dynamic_context_parallel is enabled"
            )
        if self.tensor_model_parallel_size == 1:
            warnings.warn("set sequence parallel to false as TP size is 1", stacklevel=2)
            self.sequence_parallel = False


@dataclass
class FSDPEngineConfig(EngineConfig):
    """Configuration for FSDP (Fully Sharded Data Parallel).

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        wrap_policy (Dict[str, Any]): Configuration for FSDP wrap policy.
        param_offload (bool): Whether to offload parameters to CPU, default False
        optimizer_offload (bool): Whether to offload optimizer states to CPU, default False
        offload_policy (bool): Whether to offload policy model parameters, default False
        reshard_after_forward (bool): Whether to reshard parameters after forward pass, default True
        fsdp_size (int): FSDP group size. -1 means use all available GPUs.
        forward_prefetch (bool): Whether to prefetch parameters for next forward pass, default False
        model_dtype (str): Model data type used to initialize the transformers model. default "fp32"
        use_orig_params (bool): Whether to use original parameters when initialize FSDP1, default False
        seed (int): Random seed for reproducibility.
        full_determinism (bool): If true, enable_full_determinism is called to ensure reproducible results
            in distributed training. Important: this will negatively impact performance, so only use it for
            debugging.
        mixed_precision (Optional[dict[str, Any]]): Mixed precision configuration for FSDP, default None
        dtype (str): Mixed precision training param dtype, default "bfloat16"
        use_no_sync_for_gradient_accumulation (bool): Whether to defer FSDP gradient synchronization until the
            final micro-batch. Disabling this reduces peak memory by synchronizing and resharding gradients after
            every micro-batch. default True
        pad_to_length (bool): Round every packed micro-batch up to a multiple of
            ``pad_to_length_bucket`` tokens, so the packed shape only takes a handful of distinct
            values instead of a new one per micro-batch, which avoids repeated kernel
            recompilation / autotuning. Requires ``use_remove_padding=True``. Pad tokens carry
            their own ``position_ids`` segment and are stripped before the outputs reach the loss,
            but they still cost a full forward pass. default False
        pad_to_length_bucket (int): Padding granularity in tokens, on the *global* packed sequence
            (before the sequence-parallel split). Rounded up internally to a multiple of
            ``ulysses_sequence_parallel_size``. Smaller values waste fewer tokens per micro-batch
            but admit more distinct shapes; setting it to the dynamic-batching token budget
            (``max_token_len_per_gpu * ulysses_sequence_parallel_size``) collapses every
            within-budget micro-batch onto a single shape. Only read when ``pad_to_length=True``.
            default 1024
        qat (QATEngineConfig): QAT configuration, default disabled
    """

    # ulysses_sequence_parallel_size is mutable for backward compatibility
    _mutable_fields = EngineConfig._mutable_fields | {"ulysses_sequence_parallel_size"}

    # fsdp specific flags
    wrap_policy: dict[str, Any] = field(default_factory=dict)
    offload_policy: bool = False
    reshard_after_forward: bool = True
    fsdp_size: int = -1
    forward_prefetch: bool = False
    model_dtype: str = "fp32"
    use_orig_params: bool = False
    mixed_precision: Optional[dict[str, Any]] = None
    ulysses_sequence_parallel_size: int = 1
    entropy_from_logits_with_chunking: bool = False
    entropy_from_logits_chunk_size: int = 2048
    use_torch_compile: bool = True
    entropy_checkpointing: bool = False
    use_no_sync_for_gradient_accumulation: bool = True
    strategy: str = "fsdp"
    pad_to_length: bool = False
    pad_to_length_bucket: int = 1024
    qat: QATEngineConfig = field(default_factory=QATEngineConfig)
    turbo_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        super().__post_init__()
        assert self.strategy in ["fsdp", "fsdp2", "fsdp_turbo"], f"strategy {self.strategy} not supported"


@dataclass
class VeOmniEngineConfig(EngineConfig):
    """Configuration for VeOmni.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        param_offload (bool): Whether to offload parameters to CPU, default False
        optimizer_offload (bool): Whether to offload optimizer states to CPU, default False
        fsdp_size (int): FSDP group size. -1 means use all available GPUs, default -1
        ulysses_parallel_size (int): Ulysses sequence parallel size, default 1
        expert_parallel_size (int): Expert parallel size, default 1
        init_device (str): Device to initialize model weights.
            1. `cpu`: Init parameters on CPU in rank0 only.
            2. `cuda`: Init parameters on GPU.
            3. `meta`: Init parameters on meta.
            4. `npu`: Init parameters on Ascend NPU.
            default "meta"
        enable_full_shard (bool): Enable fully shard for FSDP training (ZeRO-3), default False
        enable_fsdp_offload (bool): Enable CPU offload for FSDP1, default False
        enable_reentrant (bool): Use reentrant gradient checkpointing, default False
        attn_implementation (str): Attention implementation to use.
            1. `eager`
            2. `sdpa`
            3. `flash_attention_2`
            4. `flash_attention_3`
            5. `veomni_flash_attention_2_with_sp`
            6. `veomni_flash_attention_3_with_sp`
            7. `native-sparse`
            default "flash_attention_2"
            Note: In case VeOmni add more attn_implementation, please check https://github.com/ByteDance-Seed/VeOmni/
        moe_implementation (str): MoE implementation to use.
            1. `eager`
            2. `fused`
            default "fused"
            Note: In case VeOmni add more moe_implementation, please check https://github.com/ByteDance-Seed/VeOmni/
        cross_entropy_loss_implementation (str): Cross-entropy kernel selected via VeOmni's
            ``OpsImplementationConfig``. Common values: ``"eager"`` (default), ``"liger_kernel"``,
            ``"npu"``. See VeOmni docs for the full registry.
        rms_norm_implementation (str): RMSNorm kernel. ``"eager"`` (HF default),
            ``"triton"`` (batch-invariant Triton kernel — required to keep vexact's rollout
            and the FSDP actor bitwise-aligned on DeepSeek-V3 / Moonlight), ``"liger_kernel"``,
            ``"npu"``.
        swiglu_mlp_implementation (str): SwiGLU MLP kernel. ``"eager"`` (default) or
            ``"liger_kernel"``.
        rotary_pos_emb_implementation (str): RoPE kernel. ``"eager"`` (default), ``"triton"``
            (deterministic Triton bmm — required for bitwise-aligned RoPE on DeepSeek-V3 /
            Moonlight), ``"liger_kernel"``, ``"npu"``.
        load_balancing_loss_implementation (str): MoE load-balancing loss kernel.
            ``"eager"`` (default) or ``"triton"``.
        force_use_huggingface (bool): Force loading model from huggingface, default False
        enable_async_activation_offload (bool): Offload activations to CPU with VeOmni's
            stream-based D2H/H2D transfers. This is the only activation offload mode the VeOmni
            engine supports; ``model.enable_activation_offload`` (the synchronous
            ``saved_tensors_hooks`` path) is rejected. default False
        activation_offload_modules (list[str]): Module name patterns whose activations are
            offloaded when ``enable_async_activation_offload=True``. Supports segment-aware globs
            (``model.layers.*`` matches direct children only) and ``{*}`` for sequential groups
            (``model.layers.{*}``). Empty means auto-discovery from ``model._no_split_modules``,
            which fails loudly when the model does not declare them. default []
        activation_offload_host_cache_limit_gb (float): Upper bound in GB on the free pinned-host
            buffers that async activation offload keeps around for reuse between steps. In-flight
            offloads may exceed it; 0 disables buffer reuse. default 4.0
        basic_modules (list[str]): List of basic modules to use, default None
        forward_prefetch (bool): Whether to prefetch parameters for next forward pass, default False
        model_dtype (str): Model data type used to initialize the transformers model. default "fp32"
        seed (int): Random seed for reproducibility.
        full_determinism (bool): If true, enable_full_determinism is called to ensure reproducible results
            in distributed training. Important: this will negatively impact performance, so only use it for
            debugging.
        mixed_precision (Optional[dict[str, Any]]): Mixed precision configuration for FSDP, default None
        pad_to_length (bool): Round every packed micro-batch up to a multiple of
            ``pad_to_length_bucket`` tokens, so the packed shape only takes a handful of distinct
            values instead of a new one per micro-batch, which avoids repeated kernel
            recompilation / autotuning (the verl counterpart of VeOmni's ``train.pad_to_length``,
            which pads to a single length because its dyn-bsz collator caps the packed length --
            verl's workload-balanced ``rearrange_micro_batches`` does not, hence the buckets).
            Requires ``use_remove_padding=True``. Pad tokens carry their own ``position_ids``
            segment and are stripped before the outputs reach the loss, but they still cost a full
            forward pass. default False
        pad_to_length_bucket (int): Padding granularity in tokens, on the *global* packed sequence
            (before the sequence-parallel split). Rounded up internally to a multiple of
            ``ulysses_parallel_size``. Smaller values waste fewer tokens per micro-batch but admit
            more distinct shapes; setting it to the dynamic-batching token budget
            (``max_token_len_per_gpu * ulysses_parallel_size``) collapses every within-budget
            micro-batch onto a single shape. Only read when ``pad_to_length=True``. default 1024
        rms_norm_gated_implementation (str): Gated RMSNorm implementation (Qwen3.5 GatedDeltaNet
            ``self.norm``). ``"fla"`` uses fla.modules.FusedRMSNormGated (requires flash-linear-attention,
            GPU). ``"eager"`` (default) uses the HuggingFace Qwen3_5RMSNormGated. Qwen3.5 has no NPU
            backend today — selecting any non-eager value on NPU raises at OpSlot bind time.
        causal_conv1d_implementation (str): Varlen depthwise causal conv1d implementation (Qwen3.5
            GatedDeltaNet pre-mixer). ``"fla"`` uses fla.modules.convolution.causal_conv1d (requires
            flash-linear-attention, GPU). ``"eager"`` (default) leaves causal_conv1d_fn unset; the varlen
            training path then raises because no torch fallback handles cu_seqlens. Qwen3.5 has no NPU
            backend today — selecting any non-eager value on NPU raises at OpSlot bind time.
        chunk_gated_delta_rule_implementation (str): Chunk gated delta-rule kernel for Qwen3.5 linear
            attention. ``"fla"`` uses fla.ops.gated_delta_rule.chunk_gated_delta_rule (requires
            flash-linear-attention, GPU). ``"flash_qla"`` uses QwenLM FlashQLA (requires the optional
            flash-qla extra, Hopper SM90 only — no Ampere/Ada below or Blackwell above; SM10x wheels are
            WIP upstream). ``"eager"`` (default) uses transformers' torch_chunk_gated_delta_rule, which
            does NOT support cu_seqlens; varlen training therefore raises at runtime. Qwen3.5 has no NPU
            backend today — selecting any non-eager value on NPU raises at OpSlot bind time.

    """

    _mutable_fields = EngineConfig._mutable_fields | {"attn_implementation"}

    forward_prefetch: bool = False
    entropy_from_logits_with_chunking: bool = False
    entropy_from_logits_chunk_size: int = 2048
    use_torch_compile: bool = True
    entropy_checkpointing: bool = False
    strategy: str = "veomni"
    fsdp_size: int = -1
    ulysses_parallel_size: int = 1
    expert_parallel_size: int = 1
    seed: int = 42
    full_determinism: bool = False
    mixed_precision: bool = False
    init_device: str = "meta"
    enable_full_shard: bool = False
    ckpt_manager: Literal["dcp"] = "dcp"
    load_checkpoint_path: Optional[str] = None
    enable_fsdp_offload: bool = False
    enable_reentrant: bool = False
    attn_implementation: str = "flash_attention_2"
    moe_implementation: str = "fused"
    # Kernel-backend selectors for VeOmni's per-model patches; passed into
    # OpsImplementationConfig and consumed by apply_per_model_patches in each
    # model's device_patch.py. Defaults match VeOmni's OpsImplementationConfig
    # defaults so existing configs see no change.
    cross_entropy_loss_implementation: str = "eager"
    rms_norm_implementation: str = "eager"
    swiglu_mlp_implementation: str = "eager"
    rotary_pos_emb_implementation: str = "eager"
    load_balancing_loss_implementation: str = "eager"
    rms_norm_gated_implementation: str = "eager"
    causal_conv1d_implementation: str = "eager"
    chunk_gated_delta_rule_implementation: str = "eager"
    dsa_indexer_implementation: str = "eager"
    dsa_attention_implementation: str = "eager"
    mhc_implementation: str = "eager"
    qat_implementation: str = "none"
    force_use_huggingface: bool = False
    enable_async_activation_offload: bool = False
    activation_offload_modules: list[str] = field(default_factory=list)
    activation_offload_host_cache_limit_gb: float = 4.0
    basic_modules: Optional[list[str]] = field(default_factory=list)
    pad_to_length: bool = False
    pad_to_length_bucket: int = 1024

    def __post_init__(self):
        super().__post_init__()
        assert self.strategy in ["veomni"], f"strategy {self.strategy} not supported"

        if not math.isfinite(self.activation_offload_host_cache_limit_gb) or (
            self.activation_offload_host_cache_limit_gb < 0
        ):
            raise ValueError(
                "activation_offload_host_cache_limit_gb must be a finite non-negative value, got "
                f"{self.activation_offload_host_cache_limit_gb}."
            )

        replacements = {
            "flash_attention_2": "veomni_flash_attention_2_with_sp",
            "flash_attention_3": "veomni_flash_attention_3_with_sp",
            "flash_attention_4": "veomni_flash_attention_4_with_sp",
        }
        if self.attn_implementation in replacements:
            new_impl = replacements[self.attn_implementation]
            logger.info(f"Replacing attn_implementation from '{self.attn_implementation}' to '{new_impl}'")
            self.attn_implementation = new_impl


@dataclass
class TorchtitanEngineConfig(EngineConfig):
    """Configuration for Torchtitan.

    The inheritance from BaseConfig provides omegaconf.DictConfig-like interface for a dataclass config.

    Args:
        wrap_policy (Dict[str, Any]): Configuration for FSDP wrap policy.
        reshard_after_forward (Literal["default", "always", "never"]): The policy for applying
            `reshard_after_forward` within an FSDP setup, default "default"
        forward_prefetch (bool): Whether to prefetch parameters for next forward pass, default False
        use_orig_params (bool): Whether to use original parameters when initialize FSDP, default False
        mixed_precision (bool): Mixed precision configuration for FSDP, default False
        offload_policy (bool): Whether to offload policy model parameters, default False
        data_parallel_size (int): Data parallel group size, default 1
        data_parallel_replicate_size (int): Data parallel replicate size, default 1
        data_parallel_shard_size (int): Data parallel shard degree, default 1
        tensor_parallel_size (int): Tensor parallel size, default 1
        expert_parallel_size (int): Expert parallel size, default 1
        expert_tensor_parallel_size (int): Expert tensor parallel size, default 1
        pipeline_parallel_size (int): Pipeline parallel size, default 1
        context_parallel_size (int): Context parallel size, default 1
        attn_type (str): Attention type for torchtitan's model (e.g., "sdpa", "flex", "varlen"),
            default "flex"
        spmd_backend (str): torchtitan SPMD backend, one of "default", "full_dtensor", "spmd_types",
            default "spmd_types"
        activation_checkpoint (str): Activation checkpointing mode, one of "selective", "full", "none".
            Default "selective" (torchtitan's default). Use "none" under spmd_backend="spmd_types" with
            eager: selective/full AC recompute runs on the autograd backward
            thread where the thread-local SPMD mesh is inactive, so spmd.assert_type raises
            "no current mesh". Compiled runs recompute in-graph and are unaffected.
        strategy (str): Strategy to use for distributed training, default "torchtitan"
        seed (int): Random seed for reproducibility.
        full_determinism (bool): If true, enable_full_determinism is called to ensure reproducible results
            in distributed training. Important: this will negatively impact performance, so only use it for
            debugging.

    """

    wrap_policy: dict[str, Any] = field(default_factory=dict)
    reshard_after_forward: Literal["default", "always", "never"] = "default"
    forward_prefetch: bool = False
    use_orig_params: bool = False
    mixed_precision: bool = False
    offload_policy: bool = False
    use_torch_compile: bool = True
    entropy_from_logits_with_chunking: bool = False
    entropy_from_logits_chunk_size: int = 2048
    entropy_checkpointing: bool = False
    data_parallel_size: int = 1
    data_parallel_replicate_size: int = 1
    data_parallel_shard_size: int = 1
    tensor_parallel_size: int = 1
    expert_parallel_size: int = 1
    expert_tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    context_parallel_size: int = 1
    attn_type: str = "flex"
    spmd_backend: str = "spmd_types"
    activation_checkpoint: str = "selective"
    max_seq_len: Optional[int] = None
    strategy: str = "torchtitan"
    seed: int = 42
    full_determinism: bool = False

    def __post_init__(self):
        super().__post_init__()
        assert self.attn_type in ["flex", "flex_flash", "varlen"], (
            f"attn_type {self.attn_type} not supported (sdpa is not a valid language-model backend)"
        )
        assert self.spmd_backend in ["default", "full_dtensor", "spmd_types"], (
            f"spmd_backend {self.spmd_backend} not supported"
        )
        assert self.activation_checkpoint in ["selective", "full", "none"], (
            f"activation_checkpoint {self.activation_checkpoint} not supported"
        )
        assert self.strategy in ["torchtitan"], f"strategy {self.strategy} not supported"


@dataclass
class AutomodelEngineConfig(EngineConfig):
    """Configuration for Automodel (nemo_automodel) backend.

    The Automodel backend uses NeMoAutoModelForCausalLM for model loading and
    supports FSDP2, MegatronFSDP, and DDP distributed strategies with optional
    TP, CP, and EP parallelism.

    Args:
        strategy (str): Backend strategy identifier, must be "automodel".
        distributed_strategy (str): Distributed training strategy: "fsdp2", "megatron_fsdp", or "ddp".
        tp_size (int): Tensor parallel size.
        pp_size (int): Pipeline parallel size (only pp_size=1 supported initially).
        cp_size (int): Context parallel size.
        ep_size (int): Expert parallel size for MoE models.
        dp_replicate_size (int): Data-parallel replicate size for HSDP. 1 = pure sharding.
        sequence_parallel (bool): Enable sequence parallelism in the TP plan.
        defer_fsdp_grad_sync (bool): Defer FSDP gradient sync to the final micro-batch.
        activation_checkpointing (bool): Whether to enable activation checkpointing.
        enable_fp8 (bool): Whether to enable FP8 training.
        enable_compile (bool): Whether to enable torch.compile for the model.
        model_dtype (str): Model data type for loading weights. "fp32" loads in float32
            (matching FSDP golden), "auto" uses the dtype from the model config.
        attn_implementation (str): Attention implementation to use ("sdpa", "flash_attention_2", "eager", "te").

    Backend settings (nemo_automodel BackendConfig):
        backend_config (dict): Dict of kwargs passed directly to
            nemo_automodel.components.models.common.BackendConfig(**backend_config).
            Controls how model layers are implemented (TE vs PyTorch) and MoE dispatch.
            See automodel.yaml for all predefined keys with defaults.
            Key fields:
                attn (str): Attention backend. "te" = TransformerEngine fused attention,
                    "sdpa" = PyTorch scaled dot-product attention. Default: "sdpa".
                linear (str): Linear layer backend. "te" = TE fused linear (with FP8 support),
                    "torch" = standard PyTorch linear. Default: "te".
                rms_norm (str): RMSNorm backend. "te" = TE fused RMSNorm, "torch" = PyTorch,
                    "torch_fp32" = PyTorch in FP32 (better numerical stability for MoE).
                    Default: "torch_fp32".
                rope_fusion (bool): Enable fused RoPE kernel (requires CP=1). Default: true.
                experts (str): MoE expert computation backend.
                    "gmm" = grouped_gemm (requires pip install grouped_gemm),
                    "torch_mm" = torch._grouped_mm (no external dependency),
                    "te" = TE GroupedLinear. Default: "gmm".
                dispatcher (str): MoE token dispatch strategy.
                    "torch" = standard all-gather + local compute,
                    "deepep" = DeepEP optimized all-to-all (higher throughput).
                    Default: "torch".
                    Note: "deepep" with experts="gmm" matches the legacy enable_deepep=True behavior.
                enable_fsdp_optimizations (bool): Enable FSDP-specific optimizations in Automodel.
                    Default: false.
                enable_hf_state_dict_adapter (bool): Enable HuggingFace state dict adapter for
                    checkpoint compatibility. Default: true.
                fake_balanced_gate (bool): Use fake balanced gating for debugging. Default: false.
                fake_gate_noise (float): Noise added to fake balanced gate. Default: 0.0.
                gate_precision: Gate computation precision. Default: null (auto).
            Full reference: nemo_automodel/components/models/common/backend_config.py

    MoE / Expert Parallelism settings:
        moe_config (dict): Dict of kwargs passed directly to
            nemo_automodel.components.moe.parallelizer.MoEParallelizerConfig(**moe_config).
            Controls MoE parallelization behavior within FSDP2.
            See automodel.yaml for all predefined keys with defaults.
            Key fields:
                ignore_router_for_ac (bool): Exclude router from activation checkpointing.
                    Default: false.
                reshard_after_forward (bool): Reshard expert params after forward pass
                    (trades compute for memory). Default: false.
                lm_head_precision: Precision for the LM head. Default: null (auto).
                wrap_outer_model (bool): Whether to FSDP-wrap the outermost model module.
                    Default: true.
            Full reference: nemo_automodel/components/moe/parallelizer.py

    Mixed precision policy (FSDP2):
        mp_param_dtype (str): Parameter dtype for FSDP2 mixed precision policy.
        mp_reduce_dtype (str): Reduce dtype for FSDP2 mixed precision policy.
        mp_output_dtype (str): Output dtype for FSDP2 mixed precision policy.

    Entropy computation:
        entropy_from_logits_with_chunking (bool): Whether to use chunked entropy computation.
        use_torch_compile (bool): Whether to use torch.compile for entropy computation.
        entropy_checkpointing (bool): Whether to use checkpointing for entropy computation.
    """

    strategy: str = "automodel"
    distributed_strategy: str = "fsdp2"
    # Parallelism sizes
    tp_size: int = 1
    pp_size: int = 1
    cp_size: int = 1
    ep_size: int = 1
    dp_replicate_size: int = 1
    sequence_parallel: bool = False
    defer_fsdp_grad_sync: bool = True
    # Model settings
    activation_checkpointing: bool = False
    enable_fp8: bool = False
    enable_compile: bool = False
    model_dtype: str = "fp32"
    attn_implementation: str = "flash_attention_2"
    # Backend settings
    backend_config: dict = field(default_factory=dict)
    # MoE settings
    moe_config: dict = field(default_factory=dict)
    # Mixed precision policy
    mp_param_dtype: str = "bf16"
    mp_reduce_dtype: str = "fp32"
    mp_output_dtype: str = "bf16"
    # Entropy computation
    entropy_from_logits_with_chunking: bool = False
    entropy_from_logits_chunk_size: int = 2048
    use_torch_compile: bool = True
    entropy_checkpointing: bool = False

    def __post_init__(self):
        super().__post_init__()
        assert self.strategy == "automodel", f"strategy must be 'automodel', got {self.strategy}"
        assert self.distributed_strategy in ["fsdp2", "megatron_fsdp", "ddp"], (
            f"distributed_strategy {self.distributed_strategy} not supported"
        )
        assert self.pp_size == 1, "Pipeline parallelism (pp_size > 1) is not yet supported for automodel backend"


@dataclass
class TrainingWorkerConfig(BaseConfig):
    model_type: str = None  # model type (language_model/value_model)
    model_config: HFModelConfig = None
    engine_config: EngineConfig = None
    optimizer_config: OptimizerConfig = None
    checkpoint_config: CheckpointConfig = None
    profiler_config: ProfilerConfig = None
    # automatically select engine and optimizer function.
    # This function takes model config and the device name as parameter.
    # Users can pass in a higher-order function to take more parameters
    auto_select_engine_optim_fn: Callable[["HFModelConfig", str], tuple["EngineConfig", "OptimizerConfig"]] = None
    extra_context: dict = field(default_factory=dict)
