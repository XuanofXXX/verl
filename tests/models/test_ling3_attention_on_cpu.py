# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from verl.models.ling3 import attention
from verl.models.ling3.config import validate_parallel_config


@pytest.fixture(scope="module", autouse=True)
def single_thread_reference():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_config():
    return SimpleNamespace(
        ling_config={
            "hidden_size": 16,
            "num_attention_heads": 2,
            "head_dim": 4,
            "short_conv_kernel_size": 4,
            "rms_norm_eps": 1e-6,
            "kda_safe_gate": True,
            "kda_lower_bound": -5.0,
            "qk_nope_head_dim": 4,
            "qk_rope_head_dim": 4,
            "v_head_dim": 4,
            "kv_lora_rank": 8,
            "q_lora_rank": 8,
            "rope_theta": 6000000.0,
            "layer_group_size": 4,
            "num_hidden_layers": 24,
        }
    )


def packed(lengths, device="cpu"):
    cu = torch.tensor([0, *lengths], device=device, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return SimpleNamespace(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_q_padded=cu, max_seqlen_q=max(lengths))


def reference_kda(q, k, v, g, beta, A_log, dt_bias, cu_seqlens, **kwargs):
    """Direct delta-rule recurrence; only used to test the wrapper on CPU."""
    dtype = v.dtype
    q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
    v, beta = v.float(), beta.float()
    raw = (g.float() + dt_bias.view(k.shape[-2:])) * A_log.exp()[:, None]
    decay = (kwargs["lower_bound"] * raw.sigmoid()).exp()
    boundaries = cu_seqlens.tolist()
    outputs = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        state = torch.zeros(*k.shape[-2:], v.shape[-1], device=q.device)
        for i in range(start, end):
            state = state * decay[0, i, :, :, None]
            error = v[0, i] - torch.einsum("hd,hdv->hv", k[0, i], state)
            state = state + torch.einsum("hd,hv->hdv", k[0, i], beta[0, i, :, None] * error)
            outputs.append(torch.einsum("hd,hdv->hv", q[0, i], state) / q.shape[-1] ** 0.5)
    return torch.stack(outputs).unsqueeze(0).to(dtype), None


def reference_mla(model, hidden):
    """Independent dense HF equations, using complex RoPE and explicit softmax."""
    x = hidden[:, 0]
    t = x.shape[0]

    def norm(y, weight):
        return (y.float() / (y.float().square().mean(-1, keepdim=True) + 1e-6).sqrt()).to(y.dtype) * weight

    q = F.linear(norm(F.linear(x, model.q_a_proj.weight), model.q_a_layernorm.weight), model.q_b_proj.weight)
    q = q.view(t, model.heads, -1)
    compressed = F.linear(x, model.kv_a_proj_with_mqa.weight)
    kv = F.linear(norm(compressed[:, : model.kv_rank], model.kv_a_layernorm.weight), model.kv_b_proj.weight)
    kv = kv.reshape(t, model.heads, -1)

    def rotate(z):
        z = torch.view_as_complex(z.float().reshape(*z.shape[:-1], -1, 2).contiguous())
        phases = torch.arange(t).float()[:, None] / model.theta ** (torch.arange(model.rope // 2) * 2 / model.rope)
        return torch.view_as_real(z * torch.polar(torch.ones_like(phases), phases)[:, None]).flatten(-2)

    q = torch.cat((q[..., : model.nope], rotate(q[..., model.nope :])), -1)
    k = torch.cat((kv[..., : model.nope], rotate(compressed[:, None, model.kv_rank :]).expand(-1, model.heads, -1)), -1)
    scores = torch.einsum("thd,shd->hts", q, k) / q.shape[-1] ** 0.5
    scores = scores.masked_fill(torch.ones(t, t, dtype=torch.bool).triu(1), -torch.inf)
    o = torch.einsum("hts,shv->thv", scores.softmax(-1), kv[..., model.nope :])
    o = o * F.linear(x, model.g_proj.weight).sigmoid().unsqueeze(-1)
    return F.linear(o.flatten(-2), model.dense.weight).unsqueeze(1)


def test_mla_matches_independent_reference_and_gradients():
    torch.manual_seed(7)
    model = attention.Ling3MLA(tiny_config(), 4)
    reference = deepcopy(model)
    x = torch.randn(9, 1, 16, requires_grad=True)
    xr = x.detach().clone().requires_grad_()
    actual, _ = model(x)
    expected = reference_mla(reference, xr)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    actual.square().sum().backward()
    expected.square().sum().backward()
    torch.testing.assert_close(x.grad, xr.grad, atol=2e-6, rtol=2e-5)
    for p, r in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(p.grad, r.grad, atol=2e-6, rtol=3e-5)


@pytest.mark.parametrize("cls", [attention.Ling3KDA, attention.Ling3MLA])
def test_packing_resets_state_rope_and_convolution(cls, monkeypatch):
    monkeypatch.setattr(attention, "_chunk_kda", reference_kda)
    torch.manual_seed(11)
    model = cls(tiny_config(), 1)
    x = torch.randn(17, 1, 16, requires_grad=True)
    joined = model(x, packed_seq_params=packed([6, 11]))[0]
    separate = torch.cat((model(x[:6])[0], model(x[6:])[0]))
    torch.testing.assert_close(joined, separate, atol=2e-6, rtol=2e-5)
    joined[6:].square().sum().backward()
    assert torch.count_nonzero(x.grad[:6]) == 0
    assert x.grad[6:].abs().sum() > 0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    changed = x.detach().clone()
    changed[:6] += 10
    torch.testing.assert_close(model(changed, packed_seq_params=packed([6, 11]))[0][6:], joined[6:])


def test_kda_keeps_fp32_gate_values_and_uses_chunk_for_short_inputs(monkeypatch):
    model = attention.Ling3KDA(tiny_config(), 1)
    with torch.no_grad():
        model.A_log.fill_(0.123456789)
        model.dt_bias.fill_(-1.23456789)
    before = {n: getattr(model, n).clone() for n in ("A_log", "dt_bias")}
    model.bfloat16()
    for name, expected in before.items():
        assert getattr(model, name).dtype == torch.float32
        torch.testing.assert_close(getattr(model, name), expected, rtol=0, atol=0)
    calls = []

    def kernel(**kwargs):
        calls.append(kwargs)
        return reference_kda(**kwargs)

    monkeypatch.setattr(attention, "_chunk_kda", kernel)
    model(torch.randn(5, 1, 16, dtype=torch.bfloat16))
    assert len(calls) == 1
    assert calls[0]["output_final_state"] is False


@pytest.mark.parametrize(
    "key,value",
    [
        ("tensor_model_parallel_size", 2),
        ("context_parallel_size", 8),
        ("pipeline_model_parallel_size", 2),
        ("expert_tensor_parallel_size", 2),
        ("sequence_parallel", True),
        ("mtp_num_layers", 1),
        ("fp8", "hybrid"),
        ("bf16", False),
    ],
)
def test_unsupported_parallel_modes_fail_explicitly(key, value):
    with pytest.raises(ValueError):
        validate_parallel_config(SimpleNamespace(**{key: value}))


def test_ep_is_allowed_and_layer_schedule_is_three_to_one():
    validate_parallel_config(SimpleNamespace(expert_model_parallel_size=8))
    hf = tiny_config().ling_config
    assert [i for i in range(24) if not attention.is_kda_layer(i, hf)] == [3, 7, 11, 15, 19, 23]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for the real FLA/FA2 kernels")
@pytest.mark.parametrize("cls", [attention.Ling3KDA, attention.Ling3MLA])
def test_cuda_kernel_matches_cpu_reference(cls, monkeypatch):
    cfg = tiny_config()
    cfg.ling_config.update(head_dim=128, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)
    torch.manual_seed(13)
    cpu = cls(cfg, 1).bfloat16()
    gpu = deepcopy(cpu).cuda()
    x = torch.randn(147, 1, 16, dtype=torch.bfloat16, requires_grad=True)
    x_gpu = x.detach().cuda().requires_grad_()
    actual = gpu(x_gpu, packed_seq_params=packed([65, 82], "cuda"))[0]
    # Production CUDA uses the real kernels above; only the CPU oracle is replaced.
    monkeypatch.setattr(attention, "_chunk_kda", reference_kda)
    expected = cpu(x, packed_seq_params=packed([65, 82]))[0]
    torch.testing.assert_close(actual.float().cpu(), expected.float(), atol=0.02, rtol=0.04)
    actual.float().square().mean().backward()
    expected.float().square().mean().backward()
    torch.testing.assert_close(x_gpu.grad.float().cpu(), x.grad.float(), atol=2e-4, rtol=0.1)
