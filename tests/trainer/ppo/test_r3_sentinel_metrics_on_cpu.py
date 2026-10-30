# Copyright 2026 Individual Contributor
# Licensed under the Apache License, Version 2.0 (the "License");

"""CPU regression tests for R3's unavailable-routing sentinel."""

import torch

from verl.trainer.ppo.metric_utils import compute_per_trajectory_moe_load_counts


def test_rollout_load_balance_ignores_r3_sentinel_row():
    # Last response token has no vLLM routing capture and is represented by -1.
    routed_experts = torch.tensor(
        [
            [[0, 1], [1, 2]],
            [[1, 2], [2, 3]],
            [[-1, -1], [-1, -1]],
        ],
        dtype=torch.int64,
    )
    response_mask = torch.tensor([1, 1, 1], dtype=torch.int64)

    counts = compute_per_trajectory_moe_load_counts(
        routed_experts=routed_experts, response_mask=response_mask, num_experts=4
    )

    assert counts is not None
    # Two real tokens × top-k two; the sentinel must not be counted.
    assert counts.sum().item() == 8
    torch.testing.assert_close(counts[0], torch.tensor([1, 2, 1, 0]))
    torch.testing.assert_close(counts[1], torch.tensor([0, 1, 2, 1]))
