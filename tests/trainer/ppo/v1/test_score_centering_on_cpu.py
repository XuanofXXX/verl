# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""SC equation, sampler alignment, and the V1 actor loss (without GPUs)."""

from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict

from verl.utils.score_centering import align_sampler_topk, extract_sampler_topk, score_centering_correction
from verl.workers.config import ActorConfig, PolicyLossConfig
from verl.workers.utils.losses import ppo_loss


@pytest.mark.parametrize("k", [2, 4])
def test_gradient_matches_tail_completed_sampler(k):
    z = torch.tensor([[0.3, -0.7, 1.2, -0.2]], requires_grad=True)
    q = torch.tensor([[0.1, 0.2, 0.6, 0.1]])
    ids = q.topk(k).indices
    correction = score_centering_correction(z, ids, q.gather(-1, ids).log())
    loss = -(z.log_softmax(-1)[0, 1] - correction[0])
    (grad,) = torch.autograd.grad(loss, z)
    p = z.detach().softmax(-1)
    q_head = q.gather(-1, ids)
    tail_mask = torch.ones_like(p).scatter(-1, ids, 0)
    q_approx = p * tail_mask
    if k < 4:
        q_approx *= (1 - q_head.sum(-1, keepdim=True)) / q_approx.sum(-1, keepdim=True)
    q_approx.scatter_(-1, ids, q_head)
    expected = q_approx.clone()
    expected[0, 1] -= 1
    torch.testing.assert_close(grad, expected)


def test_on_policy_expected_gradient_zero_and_frozen_sampler():
    z = torch.tensor([[0.5, -0.2, 1.0]], requires_grad=True)
    p = z.detach().softmax(-1)
    ids = p.topk(2).indices
    qlogp = p.gather(-1, ids).log().requires_grad_()
    correction = score_centering_correction(z, ids, qlogp)
    loss = -(p * (z.log_softmax(-1) - correction[:, None])).sum()
    loss.backward()
    torch.testing.assert_close(z.grad, torch.zeros_like(z), atol=2e-7, rtol=0)
    assert qlogp.grad is None


def test_sharp_tail_and_masked_rows_are_finite():
    z = torch.tensor([[30.0, 0.0, -10.0], [0.0, 1.0, 2.0]], requires_grad=True)
    ids = torch.tensor([[0], [0]])
    qlogp = torch.tensor([[0.0], [-torch.inf]])
    c = score_centering_correction(z, ids, qlogp, chunk_size=1)
    assert torch.isfinite(c).all() and c[1] == 0
    c.sum().backward()
    assert torch.isfinite(z.grad).all()
    assert not z.grad[1].any()


def test_vllm_sampled_token_is_not_an_extra_head_entry():
    rows = [{9: SimpleNamespace(logprob=-5.0), 2: SimpleNamespace(logprob=-0.2), 3: SimpleNamespace(logprob=-2.0)}]
    ids, logps = extract_sampler_topk(rows, 2)
    assert ids == [[2, 3]]
    assert logps == [[-0.2, -2.0]]


def test_predictor_alignment_masks_observations():
    aligned = align_sampler_topk([[4], [7], [9]], [[-0.2], [-0.3], [-0.4]], 2, [1, 0, 1])
    assert aligned["sc_topk_ids"].flatten().tolist() == [0, 4, 0, 9, 0]
    assert torch.isfinite(aligned["sc_topk_logprobs"]).flatten().tolist() == [False, True, False, True, False]


def test_v1_actor_loss_uses_correction_and_masks_observations():
    def nested(rows):
        return torch.nested.as_nested_tensor(rows, layout=torch.jagged)

    data = TensorDict(
        {
            "prompts": nested([torch.ones(2, dtype=torch.long)]),
            "responses": nested([torch.ones(3, dtype=torch.long)]),
            "response_mask": nested([torch.tensor([1.0, 0.0, 1.0])]),
            "old_log_probs": nested([torch.zeros(3)]),
            "advantages": nested([torch.tensor([1.0, 100.0, -1.0])]),
        },
        batch_size=[1],
    )
    for key, value in {"dp_size": 1, "batch_num_tokens": None, "global_batch_size": None}.items():
        data.set_non_tensor(key, value)
    logp = torch.tensor([0.0, -1.0, -5.0, -2.0, 0.0], requires_grad=True)
    correction = torch.tensor([0.0, 0.2, 99.0, 0.4, 0.0], requires_grad=True)
    output = {"log_probs": nested([logp]), "score_centering_correction": nested([correction])}
    config = ActorConfig(
        strategy="megatron",
        rollout_n=1,
        ppo_micro_batch_size_per_gpu=1,
        policy_loss=PolicyLossConfig(loss_mode="score_centering"),
    )
    loss, metrics = ppo_loss(config, output, data)
    torch.testing.assert_close(loss, torch.tensor(-0.6))
    assert "actor/score_centering_abs_correction" in metrics
    loss.backward()
    torch.testing.assert_close(logp.grad, torch.tensor([0.0, -0.5, 0.0, 0.5, 0.0]))
    torch.testing.assert_close(correction.grad, -logp.grad)


def test_v1_megatron_logits_callback_preserves_score_gradient():
    # Execute the actual callback without importing CUDA engine initialization.
    import ast
    from pathlib import Path
    from typing import Callable

    path = Path(__file__).resolve().parents[4] / "verl/workers/engine/megatron/transformer_impl.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegatronEngineWithLMHead")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_lm_head_logits_processor")

    def log_probs(logits, labels):
        raise AssertionError("SC must use the joint backward, not allocate a separate full-vocab CE graph")

    namespace = dict(
        torch=torch,
        Callable=Callable,
        TensorDict=TensorDict,
        mpu=SimpleNamespace(get_tensor_model_parallel_world_size=lambda: 1),
        vocab_parallel_log_probs_from_logits=log_probs,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    z = torch.tensor([[[0.3, -0.7, 1.2, -0.2]]], requires_grad=True)
    q = torch.tensor([[[0.1, 0.2, 0.6, 0.1]]])
    ids = q.topk(2).indices
    output = namespace[method.name](
        SimpleNamespace(),
        z * 1,
        torch.tensor([[1]]),
        torch.ones(1, 1),
        calculate_sum_pi_squared=False,
        calculate_entropy=False,
        distillation_use_topk=False,
        distillation_only=False,
        logits_processor_func=None,
        batch=None,
        data_format="thd",
        sc_topk_ids=ids,
        sc_topk_logprobs=q.gather(-1, ids).log(),
    )
    loss = -(output["log_probs"] - output["score_centering_correction"]).sum()
    loss.backward()
    assert torch.isfinite(z.grad).all()
    expected_z = z.detach().clone().requires_grad_()
    correction = score_centering_correction(expected_z, ids, q.gather(-1, ids).log())
    expected_loss = -(expected_z.log_softmax(-1)[..., 1] - correction).sum()
    expected_loss.backward()
    torch.testing.assert_close(z.grad, expected_z.grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [3, 11])
@pytest.mark.parametrize("chunk_size", [1, 4, 32])
def test_chunked_joint_outputs_and_gradients_match_dense(dtype, k, chunk_size):
    from verl.utils.score_centering import score_centering_log_probs

    torch.manual_seed(42)
    # Non-contiguous input, partial final chunk, and zero-mass observation rows.
    z = torch.randn(2, 7, 11, dtype=dtype).transpose(0, 1).requires_grad_()
    q = torch.randn_like(z, dtype=torch.float32).softmax(-1)
    ids = q.topk(k).indices
    qlogp = q.gather(-1, ids).log()
    qlogp[2] = -torch.inf
    qlogp.requires_grad_()
    labels = torch.randint(11, z.shape[:-1])
    weights = torch.randn(2, *labels.shape)
    before = z.detach().clone()
    logp, correction = score_centering_log_probs(z, labels, ids, qlogp, chunk_size)

    ref = z.detach().float().requires_grad_()
    lp = ref.log_softmax(-1)
    with torch.no_grad():
        head_z = ref.gather(-1, ids)
        tail_z = ref.clone().scatter_(-1, ids, -torch.inf).logsumexp(-1, keepdim=True)
        q_head = qlogp.exp()
        q_tail = (1 - q_head.sum(-1, keepdim=True)).clamp_min(0)
        valid = torch.isfinite(qlogp).any(-1, keepdim=True)
        has_tail = torch.isfinite(tail_z) & (q_tail > 0) & valid
        ratio = q_tail.clamp_min(torch.finfo(torch.float32).tiny).log() + head_z
        ratio -= torch.where(has_tail, tail_z, 0)
        residual = torch.where(valid, q_head - torch.where(has_tail, ratio, -torch.inf).exp(), 0)
    ref_c = (residual * lp.gather(-1, ids)).sum(-1)
    ref_lp = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(logp, ref_lp, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(correction, ref_c, atol=2e-6, rtol=2e-5)
    (weights[0] * logp + weights[1] * correction).sum().backward()
    (weights[0] * ref_lp + weights[1] * ref_c).sum().backward()
    torch.testing.assert_close(z.grad, ref.grad.to(dtype), atol=2e-6 if dtype == torch.float32 else 0.008, rtol=2e-5)
    torch.testing.assert_close(z, before)
    assert qlogp.grad is None


def test_joint_backward_does_not_save_full_vocab_fp32_copies():
    from verl.utils.score_centering import score_centering_log_probs

    z = torch.randn(19, 103, dtype=torch.bfloat16, requires_grad=True)
    ids = torch.arange(5).expand(19, -1)
    qlogp = torch.full((19, 5), -3.0)
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        lp, correction = score_centering_log_probs(z, torch.zeros(19, dtype=torch.long), ids, qlogp, 4)
    # One shared original logits storage; everything else is O(tokens * topk).
    large = [t for t in saved if t.numel() == z.numel()]
    assert len(large) == 1 and large[0].data_ptr() == z.data_ptr()
    assert all(t.numel() <= ids.numel() for t in saved if t is not large[0])
    (lp - correction).sum().backward()
    assert torch.isfinite(z.grad).all()


def test_joint_logprob_only_backward():
    from verl.utils.score_centering import score_centering_log_probs

    z = torch.randn(5, 9, requires_grad=True)
    labels = torch.arange(5)
    ids = torch.zeros(5, 2, dtype=torch.long)
    qlogp = torch.full((5, 2), -torch.inf)
    lp, _ = score_centering_log_probs(z, labels, ids, qlogp, 2)
    actual = torch.autograd.grad(lp.sum(), z)[0]
    expected = torch.autograd.grad(z.log_softmax(-1).gather(-1, labels[:, None]).sum(), z)[0]
    torch.testing.assert_close(actual, expected)
