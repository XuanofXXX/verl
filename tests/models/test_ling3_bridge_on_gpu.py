# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Small native Bridge round-trip and V1 packed forward/backward integration test."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Megatron integration requires CUDA")


def test_bridge_roundtrip_and_v1_backward(tmp_path):
    from megatron.core import parallel_state
    from safetensors.torch import save_file
    from transformers import AutoConfig, PretrainedConfig

    from verl.models.ling3.attention import Ling3KDA, Ling3MLA
    from verl.models.ling3.checkpoint import expected_shapes
    from verl.models.mcore.bridge import AutoBridge
    from verl.models.mcore.model_forward_fused import fused_forward_model_engine, patch_fused_forward

    class TestLingConfig(PretrainedConfig):
        model_type = "bailing_hybrid"

    AutoConfig.register("bailing_hybrid", TestLingConfig, exist_ok=True)
    config = TestLingConfig(
        architectures=["BailingMoeV3ForCausalLM"],
        hidden_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        head_dim=128,
        intermediate_size=128,
        vocab_size=128,
        max_position_embeddings=256,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        layer_group_size=4,
        first_k_dense_replace=1,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        n_group=2,
        topk_group=1,
        routed_scaling_factor=2.5,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        qk_head_dim=192,
        v_head_dim=128,
        rope_theta=6000000.0,
        short_conv_kernel_size=4,
        kda_safe_gate=True,
        kda_lower_bound=-5.0,
        tie_word_embeddings=False,
    )
    config.save_pretrained(tmp_path)
    torch.manual_seed(17)
    weights = {}
    for name, shape in expected_shapes(config.to_dict()).items():
        value = torch.randn(shape) * 0.02
        if "norm.weight" in name:
            value = torch.ones(shape)
        # Real Ling checkpoints keep these gates and routing bias in FP32.
        if not name.endswith(("A_log", "dt_bias", "expert_bias")):
            value = value.bfloat16()
        weights[name] = value
    save_file(weights, tmp_path / "model.safetensors", metadata={"format": "pt"})
    bridge = AutoBridge.from_hf_pretrained(str(tmp_path))
    provider = bridge.to_megatron_provider(load_weights=False)
    provider.apply_overrides_and_finalize(
        dtype=torch.bfloat16,
        overrides={
            "moe_router_fusion": False,
            "recompute_granularity": "full",
            "recompute_method": "uniform",
            "recompute_num_layers": 1,
            "gradient_accumulation_fusion": False,
        },
    )
    assert provider.activation_func is torch.nn.functional.silu
    torch.cuda.set_device(0)
    torch.distributed.init_process_group("nccl", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    try:
        models = provider.provide_distributed_model(wrap_with_ddp=False)
        # V1 loads weights after mixed-precision wrapping, not in a pre-wrap hook.
        bridge.load_hf_weights(models)
        model = models[0]
        assert [type(layer.self_attention) for layer in model.module.decoder.layers] == [Ling3KDA] * 3 + [Ling3MLA]
        exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
        assert exported.keys() == weights.keys()
        for name, weight in weights.items():
            torch.testing.assert_close(exported[name], weight, rtol=0, atol=0)

        patch_fused_forward(model)
        ids = torch.nested.nested_tensor(
            [torch.randint(0, 128, (65,), device="cuda"), torch.randint(0, 128, (82,), device="cuda")],
            layout=torch.jagged,
        )
        output = fused_forward_model_engine(False)(model, ids, ids, {}, 1.0, True, 0)
        log_probs = output["log_probs"].values()
        entropy = output["entropy"].values()
        assert log_probs.numel() == 147
        assert torch.isfinite(log_probs).all() and torch.isfinite(entropy).all()
        (-log_probs.mean()).backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, name
                assert torch.isfinite(param.grad).all(), name
        # Export again after an update: this is the interface used for vLLM sync.
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param.add_(param.grad, alpha=-0.1)
        updated = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
        assert updated.keys() == weights.keys()
        assert not torch.equal(updated["lm_head.weight"], weights["lm_head.weight"])
    finally:
        parallel_state.destroy_model_parallel()
        torch.distributed.destroy_process_group()
