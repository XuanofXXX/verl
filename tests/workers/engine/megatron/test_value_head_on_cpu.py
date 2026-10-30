# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Critic construction must replace the head used by the language forward pass."""

from fnmatch import fnmatch
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from verl.models.mcore import bridge as bridge_helpers
from verl.utils import megatron_utils
from verl.workers.engine.megatron import transformer_impl as engine_impl


class LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.output_layer = nn.Linear(4, 8, bias=False)

    def forward(self, hidden):
        return self.output_layer(hidden)


class VisionLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = LanguageModel()
        self.vision_model = nn.Linear(4, 4)

    def forward(self, hidden):
        return self.language_model(hidden)


@pytest.fixture
def pipeline(monkeypatch):
    from megatron.core import parallel_state

    monkeypatch.setattr(parallel_state, "get_pipeline_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parallel_state, "get_virtual_pipeline_model_parallel_world_size", lambda: None)
    monkeypatch.setattr(parallel_state, "is_pipeline_last_stage", lambda **kwargs: True)
    return parallel_state


@pytest.mark.parametrize("nested", [False, True])
def test_value_head_replaces_forward_projection(pipeline, nested):
    model = VisionLanguageModel() if nested else LanguageModel()
    chunks = [model]
    result = bridge_helpers.make_value_model(4, False)(chunks)
    assert result is chunks
    language_model = model.language_model if nested else model
    assert isinstance(language_model.output_layer, bridge_helpers.LinearForLastLayer)
    if nested:
        assert not hasattr(model, "output_layer")
    values, bias = model(torch.randn(2, 3, 4))
    assert values.shape == (2, 3, 1)
    assert values.dtype == torch.float32
    assert bias is None
    values.sum().backward()
    assert language_model.output_layer.weight.grad is not None


def test_value_head_preserves_virtual_pipeline_selection(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "get_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(pipeline, "get_virtual_pipeline_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(pipeline, "is_pipeline_last_stage", lambda **kwargs: kwargs["vp_stage"] == 1)
    chunks = [VisionLanguageModel(), VisionLanguageModel()]
    original_head = chunks[0].language_model.output_layer
    assert bridge_helpers.make_value_model(4, False)(chunks) is chunks
    assert chunks[0].language_model.output_layer is original_head
    assert chunks[1].language_model.output_layer.out_features == 1
    assert all(not hasattr(chunk, "output_layer") for chunk in chunks)


def test_value_head_leaves_non_last_stage_unchanged(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "is_pipeline_last_stage", lambda **kwargs: False)
    model = VisionLanguageModel()
    original_head = model.language_model.output_layer
    assert bridge_helpers.make_value_model(4, False)(model) == [model]
    assert model.language_model.output_layer is original_head
    assert not hasattr(model, "output_layer")


@pytest.mark.parametrize("is_value_model", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_v1_engine_loads_backbone_and_retains_value_head(pipeline, monkeypatch, is_value_model, nested):
    model = VisionLanguageModel() if nested else LanguageModel()
    language_model = model.language_model if nested else model
    original_weight = None

    def build_module(**kwargs):
        nonlocal original_weight
        assert kwargs["wrap_config"].is_value_model == is_value_model
        if is_value_model:
            bridge_helpers.make_value_model(4, False)(model)
        original_weight = language_model.output_layer.weight.detach().clone()
        return [model], SimpleNamespace()

    def load_weights(modules, path, allowed_mismatched_params):
        assert modules == [model]
        assert path == "checkpoint"
        name = "language_model.output_layer.weight" if nested else "output_layer.weight"
        hf_weight = torch.ones(8, 4)
        if language_model.output_layer.weight.shape != hf_weight.shape:
            assert any(fnmatch(name, pattern) for pattern in allowed_mismatched_params)
        else:
            assert allowed_mismatched_params == []
            with torch.no_grad():
                language_model.output_layer.weight.copy_(hf_weight)
        assert not any(fnmatch("language_model.decoder.weight", p) for p in allowed_mismatched_params)

    monkeypatch.setattr(megatron_utils, "make_megatron_module", build_module)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    engine = SimpleNamespace(
        engine_config=SimpleNamespace(
            forward_only=False,
            use_distributed_optimizer=False,
            use_megatron_fsdp=False,
            override_mcore_model_config={},
            use_dist_checkpointing=False,
        ),
        optimizer_config={"optimizer": "adam"},
        is_value_model=is_value_model,
        model_config=SimpleNamespace(hf_config=None, local_path="checkpoint", get=lambda *args: None),
        bridge=SimpleNamespace(load_hf_weights=load_weights),
        provider=object(),
        peft_cls=None,
        routing_reweight=SimpleNamespace(active=False),
        enable_routing_reweight=False,
        enable_routing_replay=False,
        _resolve_override_ddp_config=lambda: {},
    )
    assert engine_impl.MegatronEngine._build_megatron_module(engine) == [model]
    if is_value_model:
        torch.testing.assert_close(language_model.output_layer.weight, original_weight)
        assert model(torch.randn(2, 4))[0].shape == (2, 1)
    else:
        torch.testing.assert_close(language_model.output_layer.weight, torch.ones(8, 4))
