# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Sampler top-k score centering, arXiv:2609.20807, Eq. (8).

The stored probabilities must come from the sampler at generation time, not a
later teacher/recomputed policy. Coefficients are detached; only log p carries
the policy gradient. This implementation consumes an unsharded vocabulary.
"""

import torch


def extract_sampler_topk(rows, k):
    """Discard vLLM's extra sampled-token entry, retaining the actual top-k."""
    ids, logps = [], []
    for row in rows:
        head = sorted(row.items(), key=lambda item: item[1].logprob, reverse=True)[:k]
        if len(head) != k:
            raise ValueError(f"Sampler returned fewer than {k} top-k logprobs")
        ids.append([int(token) for token, _ in head])
        logps.append([float(value.logprob) for _, value in head])
    return ids, logps


def align_sampler_topk(ids, logps, prompt_len, response_mask):
    """Align response distributions to *predictor* positions in the full input.

    The first response is predicted at prompt_len - 1. Observation/padding
    positions have no sampler distribution, represented by all -inf logprobs.
    """
    ids = torch.as_tensor(ids, dtype=torch.int64)
    logps = torch.as_tensor(logps, dtype=torch.float32)
    mask = torch.as_tensor(response_mask, dtype=torch.bool)
    if prompt_len < 1 or ids.ndim != 2 or ids.shape != logps.shape or len(ids) != len(mask):
        raise ValueError("Sampler top-k tensors must align with response tokens")
    if not torch.isfinite(logps[mask]).any(dim=-1).all():
        raise ValueError("Missing sampler distribution for an action token")
    length, k = prompt_len + len(mask), ids.shape[-1]
    full_ids = torch.zeros((length, k), dtype=torch.int64)
    full_logps = torch.full((length, k), -torch.inf)
    ids = ids.masked_fill(~mask[:, None], 0)
    logps = logps.masked_fill(~mask[:, None], -torch.inf)
    full_ids[prompt_len - 1 : length - 1] = ids
    full_logps[prompt_len - 1 : length - 1] = logps
    return {"sc_topk_ids": full_ids, "sc_topk_logprobs": full_logps}


class _ScoreCentering(torch.autograd.Function):
    """Share one logits gradient buffer between sampled log-probs and SC.

    Save the original logits and O(tokens * topk) detached coefficients only.
    Recompute softmax in bounded FP32 chunks during backward; never build a
    graph of slices whose backward allocates a full logits gradient per chunk.
    """

    @staticmethod
    def forward(ctx, logits, ids, sampler_logps, labels, chunk_size):
        shape = logits.shape[:-1]
        flat = logits.reshape(-1, logits.shape[-1])
        head_ids = ids.reshape(-1, ids.shape[-1])
        q_logps = sampler_logps.reshape_as(head_ids)
        targets = labels.reshape(-1, 1)
        residuals = torch.empty_like(q_logps, dtype=torch.float32)
        correction = torch.empty(len(flat), device=logits.device, dtype=torch.float32)
        log_probs = torch.empty_like(correction)
        for start in range(0, len(flat), chunk_size):
            sl = slice(start, start + chunk_size)
            # clone is necessary for FP32 inputs: tail masking must not mutate logits.
            z = flat[sl].float().clone()
            head = head_ids[sl]
            log_z = z.logsumexp(-1, keepdim=True)
            head_z = z.gather(-1, head)
            head_logp = head_z - log_z
            log_probs[sl] = (z.gather(-1, targets[sl]) - log_z).squeeze(-1)
            q_logp = q_logps[sl].float()
            q = q_logp.exp()
            valid = torch.isfinite(q_logp).any(-1, keepdim=True)
            q_tail = (1 - q.sum(-1, keepdim=True)).clamp(min=0)
            z.scatter_(-1, head, -torch.inf)
            log_tail_z = z.logsumexp(-1, keepdim=True)
            has_tail = torch.isfinite(log_tail_z) & (q_tail > 0) & valid
            log_ratio = q_tail.clamp_min(torch.finfo(z.dtype).tiny).log() + head_z
            log_ratio -= torch.where(has_tail, log_tail_z, torch.zeros_like(log_tail_z))
            scaled_p = torch.where(has_tail, log_ratio, -torch.inf).exp()
            residual = torch.where(valid, q - scaled_p, 0.0)
            residuals[sl] = residual
            correction[sl] = (residual * head_logp).sum(-1)
        ctx.save_for_backward(logits, ids, labels, residuals)
        ctx.chunk_size = chunk_size
        ctx.set_materialize_grads(False)
        return log_probs.reshape(shape), correction.reshape(shape)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_log_probs, grad_correction):
        logits, ids, labels, residuals = ctx.saved_tensors
        flat = logits.reshape(-1, logits.shape[-1])
        head_ids = ids.reshape_as(residuals)
        targets = labels.reshape(-1, 1)
        grad = torch.empty_like(flat)
        gl = None if grad_log_probs is None else grad_log_probs.reshape(-1, 1)
        gc = None if grad_correction is None else grad_correction.reshape(-1, 1)
        for start in range(0, len(flat), ctx.chunk_size):
            sl = slice(start, start + ctx.chunk_size)
            p = torch.softmax(flat[sl], dim=-1, dtype=torch.float32)
            # d correction / dz = scatter(residual) - p * sum(residual).
            scale = torch.zeros_like(residuals[sl, :1])
            if gc is not None:
                scale.add_(gc[sl] * residuals[sl].sum(-1, keepdim=True))
            if gl is not None:
                scale.add_(gl[sl])
            p.mul_(-scale)
            if gc is not None:
                p.scatter_add_(-1, head_ids[sl], gc[sl] * residuals[sl])
            if gl is not None:
                p.scatter_add_(-1, targets[sl], gl[sl].float())
            grad[sl] = p
        return grad.reshape_as(logits), None, None, None, None


def score_centering_log_probs(logits, labels, ids, sampler_logps, chunk_size=256):
    """Compute sampled log-probs and SC with shared, chunked backward (TP=1).

    Coefficients are frozen at forward time. Only first-order policy gradients
    are supported. The full logits and their gradient still occupy memory, but
    extra full-vocabulary FP32 saved activations are eliminated.
    """
    if logits.shape[:-1] != ids.shape[:-1] or ids.shape != sampler_logps.shape:
        raise ValueError(
            "Sampler top-k and trainer logits are not aligned: "
            f"logits={tuple(logits.shape)}, ids={tuple(ids.shape)}, sampler_logps={tuple(sampler_logps.shape)}"
        )
    if labels.shape != logits.shape[:-1]:
        raise ValueError("Labels and trainer logits are not aligned")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return _ScoreCentering.apply(logits, ids, sampler_logps, labels, chunk_size)


def score_centering_correction(logits, ids, sampler_logps, chunk_size=256):
    """Return sum_H stopgrad(q - rho*p) log(p), with a stable tail mass."""
    labels = torch.zeros(logits.shape[:-1], device=logits.device, dtype=torch.long)
    return score_centering_log_probs(logits, labels, ids, sampler_logps, chunk_size)[1]
