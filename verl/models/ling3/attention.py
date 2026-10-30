# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright 2025 Antgroup and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ling V3 attention for Megatron, preserving the HF checkpoint tensor layout.

The equations follow inclusionAI/Ling-3.0-tiny's modeling_bailing_moe_v3.py.
Unlike its inference wrapper, both convolution and KDA receive packed sequence
boundaries, and training always uses the differentiable chunk kernel.
Attention is replicated (TP=CP=1); the surrounding Megatron MoE supports EP.
"""

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


def is_kda_layer(layer_index, config):
    group = config["layer_group_size"]
    return (layer_index + 1) % group != 0 and layer_index < config["num_hidden_layers"] // group * group


def _packed_input(hidden_states, packed_seq_params):
    """Megatron SBH -> BTH (dense) or 1TH (THD), with independent sequences."""
    seq, batch, _ = hidden_states.shape
    x = hidden_states.transpose(0, 1).contiguous()
    if packed_seq_params is None:
        cu = torch.arange(batch + 1, device=x.device, dtype=torch.int32) * seq
        return x.reshape(1, batch * seq, -1), cu, seq
    if packed_seq_params.qkv_format != "thd" or batch != 1:
        raise ValueError("Ling V3 expects packed THD with batch dimension 1, or dense SBH without a mask")
    if getattr(packed_seq_params, "local_cp_size", 1) not in (None, 1):
        raise ValueError("Ling V3 attention does not support context parallelism")
    # verl's THD preprocessor includes alignment tails in these boundaries.
    # Causality makes tail padding harmless, but each next sequence must reset.
    cu = packed_seq_params.cu_seqlens_q_padded
    if cu is None:
        cu = packed_seq_params.cu_seqlens_q
    return x, cu.to(dtype=torch.int32), packed_seq_params.max_seqlen_q


def _validate_forward(attention_mask, inference_context, attention_bias):
    if inference_context is not None:
        raise NotImplementedError("Ling V3 Megatron attention is training/log-prob only; use vLLM for generation")
    if attention_mask is not None or attention_bias is not None:
        raise ValueError(
            "Ling V3 requires unmasked dense sequences or PackedSeqParams; arbitrary masks are unsupported"
        )


def _chunk_kda(**kwargs):
    from fla.ops.kda import chunk_kda

    return chunk_kda(**kwargs)


class CausalConvolution(nn.Conv1d):
    """HF-compatible [channels, 1, width] weights with FLA's packed CUDA kernel."""

    def __init__(self, channels, width):
        super().__init__(channels, channels, width, groups=channels, bias=False)

    def forward(self, x, cu_seqlens):
        if x.is_cuda:
            from fla.modules.convolution import causal_conv1d

            y, _ = causal_conv1d(x=x, weight=self.weight.squeeze(1), activation="silu", cu_seqlens=cu_seqlens)
            return y
        # CPU reference path also makes boundary/gradient tests independent of CUDA.
        boundaries = cu_seqlens.tolist()
        chunks = []
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            z = x[:, start:end].transpose(1, 2)
            z = F.conv1d(F.pad(z, (self.kernel_size[0] - 1, 0)), self.weight, groups=self.groups)
            chunks.append(F.silu(z).transpose(1, 2))
        return torch.cat(chunks, dim=1)


class Ling3KDA(nn.Module):
    def __init__(self, config, layer_number, **kwargs):
        super().__init__()
        self.config = config
        self.layer_number = layer_number
        hf = config.ling_config
        self.num_heads = hf["num_attention_heads"]
        self.head_dim = hf["head_dim"]
        self.safe_gate = hf["kda_safe_gate"]
        self.lower_bound = hf["kda_lower_bound"]
        hidden, width = hf["hidden_size"], self.num_heads * self.head_dim
        for name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
            setattr(self, name, nn.Linear(hidden, width, bias=False))
        for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
            setattr(self, name, CausalConvolution(width, hf["short_conv_kernel_size"]))
        self.b_proj = nn.Linear(hidden, self.num_heads, bias=False)
        self.A_log = nn.Parameter(torch.zeros(self.num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.o_norm = RMSNorm(self.head_dim, eps=hf["rms_norm_eps"])
        self.o_proj = nn.Linear(width, hidden, bias=False)

    def _apply(self, fn, recurse=True):
        # The checkpoint and FLA gate use FP32. Float16Module must not round them
        # to BF16 on wrapping, including when wrapping happens before HF loading.
        originals = {name: getattr(self, name).detach() for name in ("A_log", "dt_bias")}
        result = super()._apply(fn, recurse=recurse)
        for name, original in originals.items():
            param = getattr(self, name)
            param.data = original.to(device=param.device, dtype=torch.float32)
            if param.grad is not None:
                param.grad.data = param.grad.data.float()
        return result

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        packed_seq_params=None,
        inference_context=None,
        attention_bias=None,
        **kwargs,
    ):
        _validate_forward(attention_mask, inference_context, attention_bias)
        x, cu, _ = _packed_input(hidden_states, packed_seq_params)
        shape = (*x.shape[:2], self.num_heads, self.head_dim)
        q = self.q_conv1d(self.q_proj(x), cu).reshape(shape)
        k = self.k_conv1d(self.k_proj(x), cu).reshape(shape)
        v = self.v_conv1d(self.v_proj(x), cu).reshape(shape)
        o, _ = _chunk_kda(
            q=q,
            k=k,
            v=v,
            g=self.f_proj(x).reshape(shape),
            beta=self.b_proj(x).float().sigmoid(),
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            safe_gate=self.safe_gate,
            lower_bound=self.lower_bound,
            cu_seqlens=cu,
        )
        # FusedRMSNormGated computes the norm and sigmoid product in FP32 before
        # casting. Keep the same order rather than rounding the norm separately.
        norm = o.float() * torch.rsqrt(o.float().square().mean(-1, keepdim=True) + self.o_norm.eps)
        gate = self.g_proj(x).reshape(shape).float().sigmoid()
        o = (norm * self.o_norm.weight.float() * gate).to(x.dtype)
        out = self.o_proj(o.flatten(-2))
        seq, batch, hidden = hidden_states.shape
        return out.reshape(batch, seq, hidden).transpose(0, 1).contiguous(), None


def _rotary_interleaved(x, positions, theta):
    """HF interleaved pair layout -> half-split rotation, over the MLA RoPE slice."""
    dim = x.shape[-1]
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.float32) / dim))
    freqs = positions.float()[:, None] * inv_freq[None, :]
    angles = torch.cat((freqs, freqs), dim=-1)[:, None, :]
    x = x.reshape(*x.shape[:-1], dim // 2, 2).transpose(-1, -2).flatten(-2)
    first, second = x.chunk(2, dim=-1)
    return x * angles.cos().to(x.dtype) + torch.cat((-second, first), dim=-1) * angles.sin().to(x.dtype)


def _mla_attention(q, k, v, cu, max_seqlen, scale):
    if q.is_cuda:
        from flash_attn import flash_attn_varlen_func

        # FA2 requires matching Q/K/V head widths. Values are zero-padded only
        # for the kernel; attention scaling still uses the original Q/K width.
        out = flash_attn_varlen_func(
            q,
            k,
            F.pad(v, (0, q.shape[-1] - v.shape[-1])),
            cu,
            cu,
            max_seqlen,
            max_seqlen,
            softmax_scale=scale,
            causal=True,
        )
        return out[..., : v.shape[-1]]
    boundaries = cu.tolist()
    return torch.cat(
        [
            F.scaled_dot_product_attention(
                q[start:end].transpose(0, 1),
                k[start:end].transpose(0, 1),
                v[start:end].transpose(0, 1),
                is_causal=True,
                scale=scale,
            ).transpose(0, 1)
            for start, end in zip(boundaries[:-1], boundaries[1:], strict=True)
        ]
    )


class Ling3MLA(nn.Module):
    def __init__(self, config, layer_number, **kwargs):
        super().__init__()
        self.config = config
        self.layer_number = layer_number
        hf = config.ling_config
        self.heads = hf["num_attention_heads"]
        self.nope, self.rope, self.value = hf["qk_nope_head_dim"], hf["qk_rope_head_dim"], hf["v_head_dim"]
        self.kv_rank, q_rank = hf["kv_lora_rank"], hf["q_lora_rank"]
        self.theta = hf["rope_theta"]
        hidden = hf["hidden_size"]
        self.q_a_proj = nn.Linear(hidden, q_rank, bias=False)
        # The HF reference uses the norm's default 1e-6 for these two norms.
        self.q_a_layernorm = RMSNorm(q_rank)
        self.q_b_proj = nn.Linear(q_rank, self.heads * (self.nope + self.rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(hidden, self.kv_rank + self.rope, bias=False)
        self.kv_a_layernorm = RMSNorm(self.kv_rank)
        self.kv_b_proj = nn.Linear(self.kv_rank, self.heads * (self.nope + self.value), bias=False)
        self.g_proj = nn.Linear(hidden, self.heads, bias=False)
        self.dense = nn.Linear(self.heads * self.value, hidden, bias=False)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        packed_seq_params=None,
        inference_context=None,
        attention_bias=None,
        **kwargs,
    ):
        _validate_forward(attention_mask, inference_context, attention_bias)
        x, cu, max_seqlen = _packed_input(hidden_states, packed_seq_params)
        x = x.squeeze(0)
        tokens = x.shape[0]
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x))).reshape(tokens, self.heads, -1)
        q_pass, q_rot = q.split((self.nope, self.rope), dim=-1)
        compressed, k_rot = self.kv_a_proj_with_mqa(x).split((self.kv_rank, self.rope), dim=-1)
        kv = self.kv_b_proj(self.kv_a_layernorm(compressed)).reshape(tokens, self.heads, -1)
        k_pass, v = kv.split((self.nope, self.value), dim=-1)
        indices = torch.arange(tokens, device=x.device)
        positions = indices - cu[torch.bucketize(indices, cu[1:], right=True)]
        q_rot = _rotary_interleaved(q_rot, positions, self.theta)
        k_rot = _rotary_interleaved(k_rot.unsqueeze(1), positions, self.theta).expand(-1, self.heads, -1)
        q, k = torch.cat((q_pass, q_rot), -1), torch.cat((k_pass, k_rot), -1)
        o = _mla_attention(q, k, v, cu, max_seqlen, (self.nope + self.rope) ** -0.5)
        o = o * self.g_proj(x).float().sigmoid().to(x.dtype).unsqueeze(-1)
        out = self.dense(o.flatten(-2))
        seq, batch, hidden = hidden_states.shape
        return out.reshape(batch, seq, hidden).transpose(0, 1).contiguous(), None
