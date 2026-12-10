from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl.utils.megatron.deepep_multihot import enable_fused_multihot


def test_instance_only_and_unsupported_layout_fallback(monkeypatch):
    dispatcher = pytest.importorskip("megatron.core.transformer.moe.token_dispatcher")
    manager_cls = getattr(dispatcher, "_DeepepManager", None)
    if manager_cls is None or not hasattr(dispatcher, "fused_indices_to_multihot"):
        pytest.skip("Requires Megatron DeepEP multihot support")

    manager = object.__new__(manager_cls)
    other = object.__new__(manager_cls)
    manager.num_local_experts = other.num_local_experts = 32
    layer = torch.nn.Module()
    layer.token_dispatcher = SimpleNamespace(_comm_manager=manager)
    fused = Mock()
    monkeypatch.setattr(dispatcher, "fused_indices_to_multihot", fused)
    original = other._indices_to_multihot
    assert enable_fused_multihot([layer]) == enable_fused_multihot([layer]) == 1
    assert other._indices_to_multihot == original
    indices = torch.tensor([[0, -1], [2, 1]])
    probs = torch.rand(2, 2)
    for ids, weights in ((indices[:0], probs[:0]), (indices.T, probs), (indices, probs.T)):
        torch.testing.assert_close(manager._indices_to_multihot(ids, weights), original(ids, weights))
    fused.assert_not_called()
    manager._indices_to_multihot(indices, probs)
    fused.assert_called_once_with(indices, probs, 32)
