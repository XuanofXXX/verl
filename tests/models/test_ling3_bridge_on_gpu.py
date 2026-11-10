# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Small native Bridge round-trip and V1 packed forward/backward integration test."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Megatron integration requires CUDA")


def test_bridge_roundtrip_and_v1_backward(tmp_path):
    from megatron.core import parallel_state
    from safetensors.torch import save_file
    from transformers import AutoConfig, PretrainedConfig

    import verl.models.mcore  # noqa: F401 -- initialize optional-kernel compatibility before MCore
    from verl.models.ling3.checkpoint import expected_shapes
    from verl.models.mcore.bridge import AutoBridge
    from verl.models.mcore.model_forward import gptmodel_forward_model_engine

    class TestLingConfig(PretrainedConfig):
        model_type = "bailing_hybrid"

    AutoConfig.register("bailing_hybrid", TestLingConfig, exist_ok=True)
    config = TestLingConfig(
        architectures=["BailingMoeV3ForCausalLM"],
        hidden_size=128,
        num_hidden_layers=24,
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
        use_qk_norm=True,
        num_shared_experts=1,
        moe_router_enable_expert_bias=True,
        router_dtype="fp32",
        scoring_func="sigmoid",
        score_function="sigmoid",
        norm_topk_prob=True,
        topk_method="noaux_tc",
        partial_rotary_factor=0.5,
        rope_interleave=True,
        hidden_act="silu",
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
            "context_parallel_size": int(os.environ.get("LING3_TEST_CP", "1")),
            "recompute_granularity": "full",
            "recompute_method": "uniform",
            "recompute_num_layers": 1,
            "gradient_accumulation_fusion": False,
        },
    )
    assert provider.activation_func is torch.nn.functional.silu
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if "RANK" in os.environ:
        torch.distributed.init_process_group("nccl")
    else:
        torch.distributed.init_process_group("nccl", init_method=f"file://{tmp_path}/rendezvous", rank=0, world_size=1)
    try:
        from megatron.core.distributed import DistributedDataParallelConfig

        from verl.utils.megatron_utils import unwrap_model

        models = provider.provide_distributed_model(
            wrap_with_ddp=True,
            ddp_config=DistributedDataParallelConfig(
                use_distributed_optimizer=False, grad_reduce_in_fp32=True, overlap_grad_reduce=False
            ),
        )
        # V1 loads weights after mixed-precision wrapping, not in a pre-wrap hook.
        bridge.load_hf_weights(models)
        model = models[0]
        assert len(unwrap_model(model).decoder.layers) == 48
        exported = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
        assert exported.keys() == weights.keys()
        for name, weight in weights.items():
            torch.testing.assert_close(exported[name], weight, rtol=0, atol=0)

        ids = torch.nested.nested_tensor(
            [torch.randint(0, 128, (65,), device="cuda"), torch.randint(0, 128, (82,), device="cuda")],
            layout=torch.jagged,
        )

        def processor(logits, label):
            from verl.utils.score_centering import score_centering_log_probs

            top_ids = torch.arange(2, device=logits.device).expand(*label.shape, 2)
            top_logps = torch.full_like(top_ids, -2.0, dtype=torch.float32)
            logp, correction = score_centering_log_probs(logits, label, top_ids, top_logps)
            return {"log_probs": logp, "correction": correction}

        model.zero_grad_buffer()
        output = gptmodel_forward_model_engine(
            model, ids, {}, logits_processor=processor, logits_processor_args={"label": ids}, data_format="thd"
        )
        log_probs = output["log_probs"].values()
        correction = output["correction"].values()
        assert log_probs.numel() == 147
        assert torch.isfinite(log_probs).all() and torch.isfinite(correction).all()
        (-(log_probs - correction).mean()).backward()
        model.finish_grad_sync()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.main_grad is not None, name
                assert torch.isfinite(param.main_grad).all(), name
        # Exercise the optimizer's gradient-norm collective, where the original
        # full-size run failed, before exporting weights for rollout sync.
        from megatron.core.optimizer import OptimizerConfig

        from verl.utils.megatron.optimizer import get_megatron_optimizer

        optimizer = get_megatron_optimizer(
            models,
            OptimizerConfig(
                optimizer="adam",
                lr=1e-3,
                bf16=True,
                params_dtype=torch.bfloat16,
                use_distributed_optimizer=False,
                clip_grad=1.0,
            ),
        )
        successful, grad_norm, _ = optimizer.step()
        assert successful and grad_norm > 0
        updated = dict(bridge.export_hf_weights(models, cpu=True, show_progress=False))
        assert updated.keys() == weights.keys()
        assert not torch.equal(updated["lm_head.weight"], weights["lm_head.weight"])
    except BaseException:
        # Report rank-local failures before collective communicator teardown,
        # which can wait for a peer that is still compiling a kernel.
        import traceback

        traceback.print_exc()
        raise
    finally:
        parallel_state.destroy_model_parallel()
        torch.distributed.destroy_process_group()
