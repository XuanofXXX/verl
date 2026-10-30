# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Supported Ling V3 checkpoint contract and attention weight names."""

KDA_PARAMETERS = (
    "A_log",
    "dt_bias",
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "q_conv1d.weight",
    "k_conv1d.weight",
    "v_conv1d.weight",
    "f_proj.weight",
    "b_proj.weight",
    "g_proj.weight",
    "o_norm.weight",
    "o_proj.weight",
)
MLA_PARAMETERS = (
    "q_a_proj.weight",
    "q_a_layernorm.weight",
    "q_b_proj.weight",
    "kv_a_proj_with_mqa.weight",
    "kv_a_layernorm.weight",
    "kv_b_proj.weight",
    "g_proj.weight",
    "dense.weight",
)


def validate_hf_config(hf):
    """Reject unimplemented architectural variants instead of silently approximating them."""
    expected = {
        "no_kda_lora": True,
        "linear_silu": True,
        "use_qk_norm": True,
        "use_mla_nope": False,
        "scale_router_input": False,
        "num_shared_experts": 1,
        "rope_interleave": True,
        "gated_attention_proj_granularity_type": "head_wise",
        "hidden_act": "silu",
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "use_qkv_bias": False,
        "use_bias": False,
        "num_nextn_predict_layers": 0,
        "tie_word_embeddings": False,
        "rope_scaling": None,
        "attention_dropout": 0.0,
        "embedding_dropout": 0.0,
        "output_dropout": 0.0,
        "expert_swiglu_limit_list": None,
        "share_expert_swiglu_limit_list": None,
    }
    for key, value in expected.items():
        if hf.get(key, value) != value:
            raise ValueError(f"Ling V3 Bridge currently requires {key}={value!r}, got {hf[key]!r}")
    if not hf.get("q_lora_rank"):
        raise ValueError("Ling V3 Bridge currently requires MLA q_lora_rank > 0")
    if hf["qk_head_dim"] != hf["qk_nope_head_dim"] + hf["qk_rope_head_dim"]:
        raise ValueError("Ling V3 qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim")
    if hf["v_head_dim"] > hf["qk_head_dim"]:
        raise ValueError("Ling V3 FA2 path requires v_head_dim <= qk_head_dim")
    # HF always sums the best two experts per group; MCore uses topk/group_topk.
    if hf["num_experts_per_tok"] // hf["topk_group"] != 2:
        raise ValueError("Ling V3 grouped routing requires num_experts_per_tok // topk_group == 2")


def validate_parallel_config(config):
    for key in (
        "tensor_model_parallel_size",
        "context_parallel_size",
        "pipeline_model_parallel_size",
        "expert_tensor_parallel_size",
    ):
        if getattr(config, key, 1) != 1:
            raise ValueError(f"Ling V3 Bridge currently requires {key}=1; expert parallelism is supported")
    if getattr(config, "virtual_pipeline_model_parallel_size", None) not in (None, 1):
        raise ValueError("Ling V3 Bridge does not support virtual pipeline parallelism")
    if getattr(config, "sequence_parallel", False):
        raise ValueError("Ling V3 Bridge requires sequence_parallel=False")
    if getattr(config, "mtp_num_layers", None):
        raise ValueError("Ling V3 Bridge does not support MTP")
    if (
        not getattr(config, "bf16", True)
        or getattr(config, "fp16", False)
        or getattr(config, "fp8", None)
        or getattr(config, "fp4", None)
    ):
        raise ValueError("Ling V3 Bridge currently requires BF16 training")
    if getattr(config, "cuda_graph_impl", "none") != "none":
        raise ValueError("Ling V3 Bridge does not support CUDA graph capture yet")
    if getattr(config, "recompute_granularity", None) == "selective":
        raise ValueError("Ling V3 Bridge supports full-layer recompute, not selective attention recompute")
