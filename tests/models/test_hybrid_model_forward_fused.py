# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Native HybridModel output-head adaptation without constructing a Ling checkpoint."""

from types import SimpleNamespace

import pytest
import torch
from megatron.core.distributed.distributed_data_parallel import DistributedDataParallel
from megatron.core.transformer.module import Float16Module
from torch import nn

from verl.models.mcore import model_forward_fused as mff
from verl.models.mcore import util as mcore_util

pytestmark = pytest.mark.skipif(mff.HybridModel is None, reason="MCore HybridModel is unavailable")


class _Embedding(nn.Embedding):
    def forward(self, input_ids, position_ids):
        self.position_ids = position_ids
        return super().forward(input_ids).transpose(0, 1).contiguous()


class _Decoder(nn.LayerNorm):
    post_process = True

    def forward(self, hidden_states, **kwargs):
        self.seen = kwargs
        return super().forward(hidden_states)


class _OutputLayer(nn.Linear):
    def forward(self, hidden_states, weight=None, runtime_gather_output=None):
        return nn.functional.linear(hidden_states, self.weight if weight is None else weight), None


def _model():
    model = object.__new__(mff.HybridModel)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        fine_grained_activation_offloading=False,
        moe_paged_stash=False,
        moe_n_hash_layers=0,
        sequence_parallel=False,
        mtp_num_layers=0,
        use_mup=False,
        fp8=None,
        cuda_graph_impl="none",
    )
    model.pre_process = model.post_process = True
    model.mtp_process = model.share_embeddings_and_output_weights = False
    model.position_embedding_type = "none"
    model.embedding = _Embedding(128, 128)
    model.decoder = _Decoder(128)
    model.output_layer = _OutputLayer(128, 128, bias=False)
    model.pg_collection = SimpleNamespace(tp=None, cp=None)
    return model


def _reference_kernel(hidden, weight, labels, temperature, reduction, group):
    logits = nn.functional.linear(hidden.reshape(-1, hidden.shape[-1]).float(), weight.float()) / temperature
    log_probs = logits.log_softmax(-1)
    selected = log_probs.gather(-1, labels.reshape(-1, 1)).squeeze(-1)
    entropy = -(log_probs.exp() * log_probs).sum(-1)
    return selected, entropy


@pytest.fixture
def reference_kernel(monkeypatch):
    monkeypatch.setattr(mff, "linear_cross_entropy", _reference_kernel)
    monkeypatch.setattr(mff.parallel_state, "get_tensor_model_parallel_group", lambda: None)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("temperature", [0.6, 1.0])
def test_native_hybrid_outputs_and_gradients(reference_kernel, monkeypatch, tied, temperature):
    torch.manual_seed(17)
    model = _model()
    if tied:
        model.share_embeddings_and_output_weights = True
        monkeypatch.setattr(model, "shared_embedding_or_output_weight", lambda: model.embedding.weight)
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    labels = torch.tensor([[2, 3, 4, 5, 1]])
    positions = torch.arange(5).unsqueeze(0)
    packed, padding_mask = object(), torch.ones_like(ids, dtype=torch.bool)
    kwargs = dict(
        input_ids=ids, position_ids=positions, attention_mask=None, packed_seq_params=packed, padding_mask=padding_mask
    )

    logits = model(**kwargs).float() / temperature
    log_softmax = logits.log_softmax(-1)
    expected_log_probs = log_softmax.gather(-1, labels.unsqueeze(-1)).reshape(-1)
    expected_entropy = -(log_softmax.exp() * log_softmax).sum(-1).reshape(-1)
    (expected_log_probs.sum() + 0.03 * expected_entropy.sum()).backward()
    expected_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)

    def forbidden_head(*args, **kwargs):
        pytest.fail("Fused forward materialized the native output logits")

    monkeypatch.setattr(model.output_layer, "forward", forbidden_head)
    mff.patch_fused_forward(model)
    output = model(**kwargs, labels=labels, temperature=temperature)
    torch.testing.assert_close(output.log_probs, expected_log_probs)
    torch.testing.assert_close(output.entropy, expected_entropy)
    (output.log_probs.sum() + 0.03 * output.entropy.sum()).backward()
    for name, parameter in model.named_parameters():
        if name in expected_grads:
            torch.testing.assert_close(parameter.grad, expected_grads[name])
        else:
            assert parameter.grad is None
    assert output.logits is None
    assert model.post_process and model.decoder.post_process
    assert model.embedding.position_ids is positions
    assert model.decoder.seen["packed_seq_params"] is packed
    assert model.decoder.seen["padding_mask"] is padding_mask


def test_hybrid_restores_native_forward_and_stage_flag_on_error(reference_kernel, monkeypatch):
    model = _model()
    original = model.forward.__func__
    mff.patch_fused_forward(model)
    mff.patch_fused_forward(model)

    def fail(*args, **kwargs):
        raise RuntimeError("decoder failure")

    monkeypatch.setattr(model.decoder, "forward", fail)
    ids = torch.tensor([[1, 2]])
    with pytest.raises(RuntimeError, match="decoder failure"):
        model(ids, None, None, labels=ids)
    assert model.post_process and model.decoder.post_process
    mff.unpatch_fused_forward(model)
    mff.unpatch_fused_forward(model)
    assert model.forward.__func__ is original
    mff.patch_fused_forward(model)
    assert model.forward.__func__ is mff._fused_HybridModel_forward


def test_hybrid_intermediate_pipeline_stage(reference_kernel):
    model = _model()
    model.post_process = False
    ids = torch.tensor([[1, 2]])
    expected = model(ids, None, None)
    mff.patch_fused_forward(model)
    torch.testing.assert_close(model(ids, None, None), expected)
    assert not model.post_process


def test_hybrid_megatron_wrappers_and_forward_only(reference_kernel):
    model = _model()
    mixed = object.__new__(Float16Module)
    nn.Module.__init__(mixed)
    mixed.module = model
    mixed.pg_collection = SimpleNamespace(pp=SimpleNamespace(rank=lambda: 0, size=lambda: 1))
    mixed.vp_stage = mixed.vp_size = None
    mixed.float16_convertor = lambda value: value
    wrapped = object.__new__(DistributedDataParallel)
    nn.Module.__init__(wrapped)
    wrapped.module = mixed
    ids = torch.tensor([[1, 2, 3]])
    mff.patch_fused_forward(wrapped)
    with torch.no_grad():
        output = wrapped(input_ids=ids, position_ids=None, attention_mask=None, labels=ids, temperature=0.8)
        hidden = model.decoder(hidden_states=model.embedding(ids, None))
        expected, _ = _reference_kernel(hidden, model.output_layer.weight, ids, 0.8, "none", None)
    torch.testing.assert_close(output.log_probs, expected)
    assert not output.log_probs.requires_grad
    assert model.post_process


@pytest.mark.parametrize("unsupported", ["mtp", "mup", "bias", "offload"])
def test_hybrid_rejects_unsupported_output_semantics(unsupported):
    model = _model()
    if unsupported == "mtp":
        model.config.mtp_num_layers = 1
    elif unsupported == "mup":
        model.config.use_mup = True
    elif unsupported == "offload":
        model.config.fine_grained_activation_offloading = True
    else:
        model.output_layer = _OutputLayer(128, 128, bias=True)
    original = model.forward.__func__
    with pytest.raises(NotImplementedError):
        mff.patch_fused_forward(model)
    assert model.forward.__func__ is original
    assert not hasattr(model, "forward_backup")


@pytest.mark.parametrize("cp_size", [1, 8])
def test_v1_fused_packing_keeps_cp_local_rows_and_shifted_labels(reference_kernel, monkeypatch, cp_size):
    monkeypatch.setattr(mcore_util.mpu, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mcore_util.mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(mcore_util.mpu, "get_context_parallel_rank", lambda: 0)
    # Isolate rank-local computation; reconstruction uses real collectives in production.
    monkeypatch.setattr(mff, "postprocess_thd_engine", lambda output, *args, **kwargs: output)
    model = _model()
    mff.patch_fused_forward(model)
    ids = torch.nested.nested_tensor([torch.arange(1, 18), torch.arange(1, 34)], layout=torch.jagged)
    packed_ids, _, positions = mcore_util.preprocess_thd_engine(ids)
    labels, _, _ = mcore_util.preprocess_thd_engine(ids, need_roll=True)
    with torch.no_grad():
        hidden = model.decoder(hidden_states=model.embedding(packed_ids, positions))
        expected, entropy = _reference_kernel(hidden, model.output_layer.weight, labels, 0.7, "none", None)
        output = mff.fused_forward_model_engine()(model, ids, ids, {}, 0.7, True, 0)
    torch.testing.assert_close(output["log_probs"].reshape(-1), expected)
    torch.testing.assert_close(output["entropy"].reshape(-1), entropy)
    assert expected.numel() == (50 if cp_size == 1 else 10)
    torch.testing.assert_close(model.embedding.position_ids, positions)
    assert model.decoder.seen["packed_seq_params"].qkv_format == "thd"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Fused kernel requires CUDA")
def test_hybrid_real_fused_kernel_outputs_and_gradients(monkeypatch):
    """A tiny output-head check, with no checkpoint, optimizer or training loop."""
    monkeypatch.setattr(mff.parallel_state, "get_tensor_model_parallel_group", lambda: None)
    torch.manual_seed(17)
    model = _model().to(device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor([[1, 2, 3, 4, 5]], device="cuda")
    labels = torch.tensor([[2, 3, 4, 5, 1]], device="cuda")
    hidden = model.decoder(hidden_states=model.embedding(ids, None))
    expected, expected_entropy = _reference_kernel(hidden, model.output_layer.weight, labels, 0.7, "none", None)
    (expected.sum() + 0.03 * expected_entropy.sum()).backward()
    grads = {name: p.grad.clone() for name, p in model.named_parameters()}
    model.zero_grad(set_to_none=True)
    mff.patch_fused_forward(model)
    output = model(ids, None, None, labels=labels, temperature=0.7)
    torch.testing.assert_close(output.log_probs, expected, atol=2e-2, rtol=5e-3)
    torch.testing.assert_close(output.entropy, expected_entropy, atol=2e-2, rtol=5e-3)
    (output.log_probs.sum() + 0.03 * output.entropy.sum()).backward()
    for name, p in model.named_parameters():
        torch.testing.assert_close(p.grad, grads[name], atol=2e-2, rtol=5e-2)
    with torch.no_grad():
        forward_only = model(ids, None, None, labels=labels, temperature=0.7)
    assert not forward_only.log_probs.requires_grad
    torch.testing.assert_close(forward_only.log_probs, output.log_probs)
