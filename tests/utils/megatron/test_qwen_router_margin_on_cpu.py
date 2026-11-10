# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Plain Top-k safety and archived PP/CP response alignment."""

import numpy as np
import pytest
import torch

from tools.router_margin.qwen35 import compare_topk, merge_response_shards


def test_plain_topk_stability_bound_and_invariance_to_expert_order():
    rng = np.random.default_rng(20)
    x = rng.normal(size=(1000, 32))
    y = x + rng.uniform(-0.1, 0.1, size=x.shape)
    ai, bi = np.argsort(x, axis=-1)[:, -4:], np.argsort(y, axis=-1)[:, -4:]
    result = compare_topk(x, y, ai, bi[:, ::-1], k=4)
    assert result["mismatch"].any() and result["safe"].any()
    assert not result["bound_violation"].any()
    assert not result["mismatch"][result["safe"]].any()


def test_common_logit_offset_is_conservative_but_does_not_change_topk():
    x = np.arange(16, dtype=float)[None]
    ids = np.array([[12, 13, 14, 15]])
    result = compare_topk(x, x + 10, ids, ids[:, ::-1], k=4)
    assert not result["mismatch"].item()
    assert result["centered_error_linf"].item() == 0
    assert result["risk_ratio"].item() > 1


def test_exact_reference_tie_has_no_unique_certified_expert_set():
    x = np.zeros((1, 16))
    result = compare_topk(x, x, np.array([[0, 1, 2, 3]]), np.array([[1, 2, 3, 4]]), k=4)
    assert result["mismatch"].item()
    assert result["reference_tie"].item()
    assert not result["safe"].item()
    assert not result["bound_violation"].item()


@pytest.mark.parametrize("kind", ["nonfinite", "duplicate", "not_topk"])
def test_bad_native_capture_is_rejected(kind):
    x = np.arange(16, dtype=float)[None]
    ids = np.array([[12, 13, 14, 15]])
    if kind == "nonfinite":
        x[0, 0] = np.nan
    elif kind == "duplicate":
        ids[0, 0] = ids[0, 1]
    else:
        ids[0, 0] = 0
    with pytest.raises(ValueError):
        compare_topk(x, x, ids, ids, k=4)


def shard(positions, layer):
    return {
        "sample": "fixed",
        "positions": torch.tensor(positions),
        "layers": {
            layer: {
                "logits": torch.tensor(positions)[:, None].expand(-1, 4).float(),
                "indices": torch.tensor([[0, 1]]).expand(len(positions), -1),
            }
        },
    }


def test_pp_cp_merge_keeps_only_exact_response_source_positions():
    sample = {"id": "fixed", "prefix_length": 3, "input_ids": [10, 11, 12, 13, 14, 15]}
    payloads = [shard([0, 1, 2, -1], 0), shard([3, 4, 5, -1], 0), shard([0, 1, 2, -1], 1), shard([3, 4, 5, -1], 1)]
    merged = merge_response_shards(payloads, sample, layers=2, experts=4, k=2)
    assert set(merged) == {0, 1}
    assert merged[0]["logits"][:, 0].tolist() == [2, 3, 4]
    with pytest.raises(ValueError, match="more than one"):
        merge_response_shards(payloads + [payloads[0]], sample, layers=2, experts=4, k=2)
    with pytest.raises(ValueError, match="Missing"):
        merge_response_shards(payloads[:-1], sample, layers=2, experts=4, k=2)
