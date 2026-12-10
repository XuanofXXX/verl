import numpy as np
import pytest

from scripts.analysis.ling3_router_probe import digest_ids, set_statistics, validate_routes


def test_route_capture_excludes_dense_layer_and_requires_real_unique_ids():
    raw = np.zeros((2, 24, 8), dtype=np.int32)
    raw[:, 1:] = np.arange(8)
    routes = validate_routes(raw, 2)
    assert routes.shape == (2, 23, 8)
    assert routes.dtype == np.int16
    with pytest.raises(ValueError, match="Unaligned"):
        validate_routes(raw[:-1], 2)
    raw[1, 22] = 0
    with pytest.raises(ValueError, match="Duplicate"):
        validate_routes(raw, 2)


def test_set_metrics_ignore_order_but_count_replacement_and_jaccard():
    a = np.broadcast_to(np.arange(8), (2, 23, 8)).copy()
    b = a[:, :, ::-1].copy()
    equal = set_statistics(a, b)
    assert (equal["exact_count"] == 2).all()
    assert (equal["overlap_sum"] == 2).all()
    b[0, 0, 0] = 99
    stats = set_statistics(a, b)
    assert stats["any_layer_changed_count"] == 1
    assert stats["exact_count"][0] == 1
    assert stats["replaced_sum"][0] == 1
    assert stats["overlap_sum"][0] == 1 + 7 / 8
    assert stats["jaccard_sum"][0] == pytest.approx(1 + 7 / 9)


def test_token_hash_depends_on_order_and_exact_tokens():
    assert digest_ids([1, 2, 3]) == digest_ids(np.array([1, 2, 3], dtype=np.int64))
    assert digest_ids([1, 2, 3]) != digest_ids([3, 2, 1])
