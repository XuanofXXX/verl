# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Independent safety-bound, token-alignment and capture regression checks."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from tools.router_margin.analyze import compare, routing_geometry, validate_pair
from tools.router_margin.common import ResponseCapture, digest

CONFIG = {"num_experts": 16, "num_experts_per_tok": 3, "n_group": 4, "topk_group": 2}


def native(scores):
    """Scalar oracle independent of the vectorized geometry implementation."""
    decisions = []
    for row in scores:
        groups = [sum(sorted(row[g * 4 : (g + 1) * 4])[-2:]) for g in range(4)]
        selected_groups = sorted(range(4), key=lambda g: groups[g])[-2:]
        candidates = [e for e in range(16) if e // 4 in selected_groups]
        decisions.append(sorted(candidates, key=lambda e: row[e])[-3:])
    logits = np.log(scores / (1 - scores))
    return {"scores": scores, "logits": logits, "indices": np.array(decisions)}


def test_bounded_perturbations_cannot_flip_certified_group_or_expert_sets():
    rng = np.random.default_rng(42)
    a = rng.uniform(0.1, 0.9, size=(2000, 16)).astype(np.float32)
    b = (a + rng.uniform(-0.025, 0.025, size=a.shape)).astype(np.float32)
    metrics = compare(native(a), native(b), CONFIG)
    assert metrics["mismatch"].any()
    assert metrics["joint_safe"].any()
    assert not metrics["group_bound_violation"].any()
    assert not metrics["expert_bound_violation"].any()
    assert not metrics["mismatch"][metrics["joint_safe"]].any()
    assert metrics["native_selection_valid"].all()


def test_large_error_does_not_necessarily_change_routes_and_order_is_ignored():
    a = np.linspace(0.1, 0.8, 16)[None].astype(np.float32)
    reference, shifted = native(a), native(a + 0.05)
    shifted["indices"] = shifted["indices"][:, ::-1]
    metrics = compare(reference, shifted, CONFIG)
    assert not metrics["mismatch"].any()
    assert metrics["expert_overlap"].item() == 1
    assert metrics["gate_mass_regret"].item() == 0
    assert not metrics["expert_safe"].item()


def test_group_mask_changes_are_not_claimed_as_same_candidate_expert_bound():
    scores = np.array(
        [[0.9, 0.8, 0.1, 0.1, 0.8, 0.7, 0.1, 0.1, 0.79, 0.7, 0.1, 0.1, 0.2, 0.1, 0.1, 0.1]], dtype=np.float32
    )
    other = scores.copy()
    other[0, 8] += 0.03
    metrics = compare(native(scores), native(other), CONFIG)
    assert not metrics["same_groups"].item()
    assert not metrics["expert_eligible"].item()


def test_tie_is_not_certified_and_duplicate_or_nonfinite_capture_fails():
    scores = np.full((1, 16), 0.5, dtype=np.float32)
    capture = native(scores)
    assert routing_geometry(scores, CONFIG)["group_margin"].item() == 0
    metrics = compare(capture, capture, CONFIG)
    assert not metrics["joint_safe"].item()
    broken = deepcopy(capture)
    broken["indices"][0, 0] = broken["indices"][0, 1]
    with pytest.raises(ValueError, match="Repeated expert"):
        compare(capture, broken, CONFIG)
    broken = deepcopy(capture)
    broken["scores"][0, 0] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        compare(capture, broken, CONFIG)


def test_native_selector_reconstruction_difference_is_visible():
    scores = np.linspace(0.1, 0.8, 16)[None].astype(np.float32)
    a, b = native(scores), native(scores)
    b["indices"][0, 0] = 0  # Outside the reconstructed winning groups.
    metrics = compare(a, b, CONFIG)
    assert metrics["mismatch"].item()
    assert not metrics["native_selection_valid"].item()
    assert not metrics["expert_eligible"].item()


def sample():
    ids = [11, 12, 13, 14, 15, 16]
    return {"id": "fixed", "input_ids": ids, "prefix_length": 3, "tokens_sha256": digest(ids)}


def test_decode_capture_excludes_prefill_and_final_unconsumed_token():
    capture = ResponseCapture(sample(), [1])
    bias = torch.zeros(4)
    # Prefill consumes positions 0,1,2; then cached decode consumes 3 and 4.
    for positions in [[0, 1, 2], [3], [4]]:
        hidden = torch.tensor(positions)[:, None].expand(-1, 5).float()
        logits = hidden[:, :4]
        capture.record(1, logits, torch.tensor([[0, 1]]).expand(len(positions), -1), hidden, bias)
    payload = capture.finish({})
    assert payload["positions"].tolist() == [2, 3, 4]
    assert payload["layers"][1]["hidden"][:, 0].tolist() == [2, 3, 4]
    with pytest.raises(ValueError, match="coverage mismatch"):
        ResponseCapture(sample(), [1]).finish({})


def test_capture_rejects_lossy_common_hidden_storage():
    capture = ResponseCapture(sample(), [1])
    with pytest.raises(ValueError, match="lose information"):
        capture.record(
            1, torch.ones(3, 4), torch.tensor([[0, 1]]).expand(3, -1), torch.full((3, 5), 1.00123), torch.zeros(4)
        )


def test_same_hidden_control_rejects_different_hidden_values():
    s = sample()
    a = {
        "metadata": {"checkpoint_identity": "frozen", "weight_checks": {1: "same"}},
        "sample": s,
        "positions": torch.tensor([2, 3, 4]),
        "layers": {1: {"hidden": torch.ones(3, 5, dtype=torch.bfloat16)}},
    }
    b = deepcopy(a)
    validate_pair(a, b, s, "frozen", require_common_hidden=True)
    b["layers"][1]["hidden"][0, 0] = 2
    with pytest.raises(ValueError, match="different inputs"):
        validate_pair(a, b, s, "frozen", require_common_hidden=True)


@pytest.mark.parametrize("field", ["checkpoint", "tokens", "positions", "weights"])
def test_comparison_fails_closed_on_misalignment(field):
    s = sample()
    a = {
        "metadata": {"checkpoint_identity": "frozen", "weight_checks": {1: "same"}},
        "sample": s,
        "positions": torch.tensor([2, 3, 4]),
        "layers": {1: {}},
    }
    b = deepcopy(a)
    validate_pair(a, b, s, "frozen")
    if field == "checkpoint":
        b["metadata"]["checkpoint_identity"] = "updated"
    elif field == "tokens":
        b["sample"]["input_ids"][0] = 99
    elif field == "positions":
        b["positions"] = torch.tensor([2, 3, 3])
    else:
        b["metadata"]["weight_checks"][1] = "different"
    with pytest.raises(ValueError):
        validate_pair(a, b, s, "frozen")
