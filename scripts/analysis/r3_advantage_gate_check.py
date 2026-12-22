# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exhaustively check advantage-dependent routing on small synthetic groups.

Run on CPU with .venv/bin/python scripts/analysis/r3_advantage_gate_check.py.
Gradients use the ascent convention. No model weights or training data are read.
"""

import itertools

import torch


def check_bernoulli():
    # One shared logit parameter. At theta=0, q=p_R=0.5 and p_N=0.6.
    y = torch.tensor([0.0, 1.0])
    for mode, expected in [("RR", 0.0), ("NN", 0.0), ("RN", 0.05), ("NR", -0.05)]:
        for exact_is in (False, True):
            grad = 0.0
            for sign, route in zip((1, -1), mode, strict=True):
                p = 0.5 if route == "R" else 0.6
                weight = torch.where(y == 1, p, 1 - p) / 0.5 if exact_is else 1.0
                grad += 0.5 * sign * (weight * (y - p)).mean().item()
            assert abs(grad - (0.0 if exact_is else expected)) < 1e-12
            print(f"{mode} exact_is={exact_is}  E[g]={grad:+.6f}")


def check_group(rewards, clipped):
    # Four sessions with different lengths. Two route-dependent Jacobians
    # act on the same parameter vector, with the old/new ratios fixed at theta=0.
    n = len(rewards)
    rows = torch.arange(n).repeat_interleave(torch.arange(1, n + 1))
    theta = torch.zeros(3, requires_grad=True)
    features = torch.randn(2, len(rows), 3)
    logp = torch.nn.functional.logsigmoid(features @ theta)
    ratio0 = torch.ones_like(logp)
    weights = torch.ones_like(logp)
    if clipped:
        # Stay away from subgradient conventions at 0.8, 1.28 and 3.
        r = torch.tensor([0.65, 0.74, 0.91, 0.96, 1.02, 1.15, 1.35, 1.56, 2.4, 3.5])
        ratio0 = torch.stack([r, r.roll(3)])
        weights = torch.rand_like(logp) + 0.5
    old = logp.detach() - ratio0.log()
    ratio = (logp - old).exp()
    adv = torch.tensor(rewards, dtype=logp.dtype)
    adv = (adv - adv.mean()) / (adv.std() + 1e-6)
    mass = adv.relu().mean()

    def grad(obj):
        return torch.autograd.grad(obj, theta, retain_graph=True)[0]

    def objective(a, pos, neg):
        a = a[rows]
        r = torch.where(a > 0, ratio[pos], ratio[neg])
        w = torch.where(a > 0, weights[pos], weights[neg])
        val = torch.minimum(a * r, a * r.clamp(0.8, 1.28))
        return (w * torch.where(a < 0, torch.maximum(val, 3 * a), val)).mean()

    for pos, neg in itertools.product(range(2), repeat=2):
        permuted = torch.stack([objective(adv[list(ix)], pos, neg) for ix in itertools.permutations(range(n))])
        null = grad(permuted.mean())
        mask_pos = ratio0[pos] < 1.28
        mask_neg = (ratio0[neg] > 0.8) & (ratio0[neg] < 3)
        delta = weights[pos] * mask_pos * ratio[pos] - weights[neg] * mask_neg * ratio[neg]
        analytic = grad(mass * delta.mean())
        torch.testing.assert_close(analytic, null, atol=1e-12, rtol=0)
        if not clipped and len(set(rewards)) == 2:
            f = (adv > 0).double().mean()
            mix = (1 - f) * objective(adv, pos, pos) + f * objective(adv, neg, neg)
            torch.testing.assert_close(grad(objective(adv, pos, neg)) - null, grad(mix), atol=1e-12, rtol=0)
        print(f"rewards={rewards} clipped={clipped} routes={pos}{neg}  null_norm={null.norm().item():.6f}")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(42)
    check_bernoulli()
    for reward_group in ([1, 0, 0, 0], [1, 0, 0.25, -1]):
        for with_clip in (False, True):
            check_group(reward_group, with_clip)
