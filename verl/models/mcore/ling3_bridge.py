# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Native NVIDIA Megatron-Bridge registration for Ling-3.0-tiny.

Uses GPTModel/TE MoE for the V1 engine and HF-shaped replicated attention
weights. AutoBridge's ordinary conversion tasks therefore handle both HF
loading and live actor -> rollout weight export without a second adapter API.
"""

from copy import deepcopy
from dataclasses import dataclass

from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry
from megatron.bridge.models.conversion.model_bridge import MegatronModelBridge
from megatron.bridge.models.conversion.param_mapping import AutoMapping, GatedMLPMapping, ReplicatedMapping
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.core.extensions.transformer_engine import TENorm
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_decoder_block_spec
from megatron.core.models.gpt.gpt_model import GPTModel
from megatron.core.transformer.spec_utils import ModuleSpec
from torch.nn import functional as F

from verl.models.ling3.attention import Ling3KDA, Ling3MLA, is_kda_layer
from verl.models.ling3.config import KDA_PARAMETERS, MLA_PARAMETERS, validate_hf_config, validate_parallel_config


def ling3_layer_spec(config, vp_stage=None):
    validate_parallel_config(config)
    block = get_gpt_decoder_block_spec(config, use_transformer_engine=True, vp_stage=vp_stage)
    # MCore reuses the same spec object for all dense/MoE layers. Copy each
    # before changing its attention, or the last MLA assignment affects all.
    block.layer_specs = [deepcopy(spec) for spec in block.layer_specs]
    for index, spec in enumerate(block.layer_specs):
        sub = spec.submodules
        sub.input_layernorm = TENorm
        sub.self_attention = ModuleSpec(module=Ling3KDA if is_kda_layer(index, config.ling_config) else Ling3MLA)
        sub.sharded_state_dict_keys_map = {
            key: value
            for key, value in sub.sharded_state_dict_keys_map.items()
            if not key.startswith("input_layernorm") and not key.startswith("self_attention")
        }
    return block


@dataclass
class Ling3ModelProvider(GPTModelProvider):
    ling_config: dict | None = None

    def provide(self, pre_process=None, post_process=None, vp_stage=None):
        validate_parallel_config(self)
        return super().provide(pre_process=pre_process, post_process=post_process, vp_stage=vp_stage)


@MegatronModelBridge.register_bridge(
    source="BailingMoeV3ForCausalLM", target=GPTModel, model_type="bailing_hybrid", provider=Ling3ModelProvider
)
class Ling3Bridge(MegatronModelBridge):
    def provider_bridge(self, hf_pretrained):
        hf = hf_pretrained.config.to_dict()
        validate_hf_config(hf)
        # The shipped remote Config class omits its class-level model_type.
        # Keep exported HF configs identifiable even after AutoConfig.to_dict().
        hf["model_type"] = "bailing_hybrid"
        first_dense, layers = hf["first_k_dense_replace"], hf["num_hidden_layers"]
        return Ling3ModelProvider(
            ling_config=hf,
            num_layers=layers,
            hidden_size=hf["hidden_size"],
            num_attention_heads=hf["num_attention_heads"],
            num_query_groups=hf["num_attention_heads"],
            kv_channels=hf["head_dim"],
            ffn_hidden_size=hf["intermediate_size"],
            vocab_size=hf["vocab_size"],
            seq_length=hf["max_position_embeddings"],
            init_method_std=hf["initializer_range"],
            layernorm_epsilon=hf["rms_norm_eps"],
            normalization="RMSNorm",
            gated_linear_unit=True,
            activation_func=F.silu,
            add_bias_linear=False,
            add_qkv_bias=False,
            share_embeddings_and_output_weights=False,
            hidden_dropout=0.0,
            attention_dropout=0.0,
            # MLA applies its own RoPE to its 64-dimensional slice. GPTModel
            # must neither add absolute embeddings nor apply its default RoPE.
            position_embedding_type="none",
            transformer_layer_spec=ling3_layer_spec,
            sequence_parallel=False,
            moe_grouped_gemm=True,
            num_moe_experts=hf["num_experts"],
            moe_ffn_hidden_size=hf["moe_intermediate_size"],
            moe_layer_freq=[0] * first_dense + [1] * (layers - first_dense),
            moe_shared_expert_intermediate_size=hf["moe_shared_expert_intermediate_size"],
            moe_shared_expert_gate=False,
            moe_router_topk=hf["num_experts_per_tok"],
            moe_router_score_function="sigmoid",
            moe_router_enable_expert_bias=True,
            moe_router_dtype="fp32",
            moe_router_bias_update_rate=0.0,
            moe_router_num_groups=hf["n_group"],
            moe_router_group_topk=hf["topk_group"],
            moe_router_topk_scaling_factor=hf["routed_scaling_factor"],
            moe_router_load_balancing_type="none",
            moe_token_dispatcher_type="alltoall",
            mtp_num_layers=0,
        )

    @classmethod
    def megatron_to_hf_config(cls, provider):
        return deepcopy(provider.ling_config)

    def mapping_registry(self):
        mappings = [
            AutoMapping(megatron_param=m, hf_param=h)
            for m, h in {
                "embedding.word_embeddings.weight": "model.word_embeddings.weight",
                "output_layer.weight": "lm_head.weight",
                "decoder.final_layernorm.weight": "model.norm.weight",
                "decoder.layers.*.input_layernorm.weight": "model.layers.*.input_layernorm.weight",
                "decoder.layers.*.pre_mlp_layernorm.weight": "model.layers.*.post_attention_layernorm.weight",
                "decoder.layers.*.mlp.linear_fc1.layer_norm_weight": "model.layers.*.post_attention_layernorm.weight",
                "decoder.layers.*.mlp.router.weight": "model.layers.*.mlp.gate.weight",
                "decoder.layers.*.mlp.router.expert_bias": "model.layers.*.mlp.gate.expert_bias",
            }.items()
        ]
        # Concrete layer indices disambiguate q_proj/g_proj and their different
        # shapes in KDA vs MLA. No fused transpose/split is needed for attention.
        hf = self.hf_config.to_dict()
        for index in range(hf["num_hidden_layers"]):
            names = KDA_PARAMETERS if is_kda_layer(index, hf) else MLA_PARAMETERS
            mappings.extend(
                ReplicatedMapping(
                    megatron_param=f"decoder.layers.{index}.self_attention.{name}",
                    hf_param=f"model.layers.{index}.attention.{name}",
                )
                for name in names
            )
        for mcore, hf_mlp in (
            ("mlp", "mlp"),
            ("mlp.shared_experts", "mlp.shared_experts"),
            ("mlp.experts", "mlp.experts.*"),
            ("mlp.experts.local_experts.*", "mlp.experts.*"),
        ):
            suffix = "*" if mcore == "mlp.experts" else ""
            prefix = f"decoder.layers.*.{mcore}"
            hf_prefix = f"model.layers.*.{hf_mlp}"
            mappings.append(
                AutoMapping(
                    megatron_param=f"{prefix}.linear_fc2.weight{suffix}", hf_param=f"{hf_prefix}.down_proj.weight"
                )
            )
            mappings.append(
                GatedMLPMapping(
                    megatron_param=f"{prefix}.linear_fc1.weight{suffix}",
                    gate=f"{hf_prefix}.gate_proj.weight",
                    up=f"{hf_prefix}.up_proj.weight",
                )
            )
        return MegatronMappingRegistry(*mappings)
