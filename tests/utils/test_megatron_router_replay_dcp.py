# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron")

import verl.utils.megatron.router_replay_utils as router_utils
from verl.utils.dynamic_cp_scheduler import DCP_SAMPLE_IDS
from verl.workers.engine.megatron.transformer_impl import _attach_dcp_recorded_routes


def _nested(parts):
    return torch.nested.as_nested_tensor(parts, layout=torch.jagged)


def test_router_record_and_replay_use_dynamic_cp_size(monkeypatch):
    calls = []
    gathered_dtypes = []
    router = SimpleNamespace(recorded_topk_idx=torch.tensor([[1], [2]]))
    monkeypatch.setattr(router_utils.RouterReplayHelper, "get_micro_batch_router_list", lambda *_args: [router])
    monkeypatch.setattr(
        router_utils,
        "gather_from_sequence_parallel_region",
        lambda tensor, **_kwargs: gathered_dtypes.append(tensor.dtype) or tensor,
    )
    monkeypatch.setattr(router_utils, "scatter_to_sequence_parallel_region", lambda tensor: tensor)
    monkeypatch.setattr(router_utils, "get_current_rank_layer_info", lambda *_args: {"start": 0, "end": 1})
    monkeypatch.setattr(router_utils, "device_name", "cpu")

    # The route tensor reaches preprocess_thd_engine only on the replay side, and by
    # then it is back to int16; input_ids arrive as int64.
    def fake_preprocess(value, **kwargs):
        calls.append(kwargs["local_cp_size"])
        if value.dtype == torch.int16:
            value = torch.tensor([[[[1]], [[2]]]], dtype=torch.int16)
        return value, object(), None

    # postprocess_thd_engine is dtype- and trailing-shape-preserving, so it hands
    # back the uint8 payload merge_router_topk_indices fed into the collectives.
    payload = torch.tensor([[[1]], [[2]]], dtype=torch.int16).view(torch.uint8)
    monkeypatch.setattr(router_utils, "preprocess_thd_engine", fake_preprocess)
    monkeypatch.setattr(
        router_utils,
        "postprocess_thd_engine",
        lambda output, _packed, _input_ids, _batch_size, **kwargs: (
            calls.append(kwargs["local_cp_size"]) or _nested([payload])
        ),
    )

    input_ids = _nested([torch.arange(2)])
    recorded = []
    config = SimpleNamespace(fp8=None, num_layers=1, moe_layer_freq=1)
    router_utils.merge_router_topk_indices(None, input_ids, recorded, config, local_cp_size=2)

    # int16 has no NCCL datatype, so the collective must see the uint8 view while the
    # recorded routes land back as int16.
    assert gathered_dtypes == [torch.uint8]
    assert recorded[0].dtype == torch.int16

    target = {}
    router.set_target_indices = lambda indices, replay_mask=None: target.update(indices=indices, mask=replay_mask)
    router.set_drift_layer_idx = lambda layer_idx: target.update(layer_idx=layer_idx)
    router.set_native_baseline_indices = lambda indices: target.update(baseline=indices)
    router_utils.set_router_replay_data(recorded[0], None, config, local_cp_size=2)

    assert calls == [2, 2, 2]
    torch.testing.assert_close(target["indices"], torch.tensor([[1], [2]]))
    # Non-leaders must still execute restoration collectives, but retain no CPU map.
    calls.clear()
    discarded = []
    router_utils.merge_router_topk_indices(None, input_ids, discarded, config, local_cp_size=2, retain=False)
    assert calls == [2, 2]
    assert discarded == []


def test_r3_alignment_mask_and_dcp_collection():
    input_ids = _nested([torch.arange(4), torch.arange(3)])
    routes = _nested(
        [
            torch.full((3, 1, 1), 1, dtype=torch.int16),
            torch.full((3, 1, 1), 2, dtype=torch.int16),
        ]
    )
    aligned = router_utils.align_r3_router_replay_data(routes, input_ids)
    mask = router_utils.build_r3_replay_mask(
        input_ids,
        torch.tensor([[1, 1], [0, 0]], dtype=torch.bool),
    )

    assert [part.shape[0] for part in aligned.unbind()] == [4, 3]
    assert [part.tolist() for part in mask.unbind()] == [
        [True, True, True, False],
        [False, False, False],
    ]

    losses = [{DCP_SAMPLE_IDS: [1]}, {DCP_SAMPLE_IDS: [0]}]
    _attach_dcp_recorded_routes(losses, aligned)
    assert [part.shape[0] for part in losses[0]["model_output"]["routed_experts"].unbind()] == [4]
    assert [part.shape[0] for part in losses[1]["model_output"]["routed_experts"].unbind()] == [3]


def test_pp_gather_delegates_nested_routes_to_bounded_collector(monkeypatch):
    import verl.utils.megatron.router_map_gather as collector

    local = _nested([torch.tensor([[[1]], [[2]]], dtype=torch.int16)])
    expected = _nested([torch.tensor([[[1], [3]], [[2], [4]]], dtype=torch.int16)])
    group = object()
    monkeypatch.setattr(router_utils.mpu, "get_pipeline_model_parallel_group", lambda: group)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _group: 2)

    def collect(value, pp_group, device, *, layer_counts_by_stage):
        assert value is local
        assert pp_group is group
        assert layer_counts_by_stage is None
        return expected

    monkeypatch.setattr(collector, "gather_nested_router_maps", collect)
    config = SimpleNamespace(pipeline_model_parallel_size=2, virtual_pipeline_model_parallel_size=None)
    assert router_utils.pp_gather(local, config) is expected


def test_pp_gather_supports_zero_layer_bshd_stage(monkeypatch):
    local = torch.empty((1, 3, 0, 2), dtype=torch.int16)
    remote = torch.arange(12, dtype=torch.int16).reshape(1, 3, 2, 2)
    collective_calls = []

    monkeypatch.setattr(router_utils, "device_name", "cpu")
    monkeypatch.setattr(router_utils.mpu, "get_pipeline_model_parallel_group", lambda: object())
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _group: 2)

    def fake_all_gather(tensor_list, tensor, group, async_op=False):
        collective_calls.append((tuple(tensor.shape), async_op))
        if tensor.numel() == 1:
            tensor_list[0].fill_(0)
            tensor_list[1].fill_(2)
            return
        tensor_list[0].zero_()
        tensor_list[1].copy_(remote.contiguous().view(torch.uint8))

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    config = SimpleNamespace(pipeline_model_parallel_size=2, virtual_pipeline_model_parallel_size=None)

    routes = router_utils.pp_gather(local, config)

    assert collective_calls == [((1,), False), ((1, 3, 2, 4), False)]
    assert routes.shape == remote.shape
    torch.testing.assert_close(routes, remote)


def test_reorder_and_merge_vpp_layers_keeps_dense_chunk_placeholder(monkeypatch):
    empty_chunk = torch.empty((1, 3, 0, 2), dtype=torch.int16)
    moe_chunk = torch.arange(6, dtype=torch.int16).reshape(1, 3, 1, 2)
    monkeypatch.setattr(router_utils, "get_schedule_table", lambda *_args: [(0, 0), (0, 1)])

    routes = router_utils.reorder_and_merge_vpp_layers([empty_chunk, moe_chunk], 1, 2, 1)

    assert routes.shape == moe_chunk.shape
    torch.testing.assert_close(routes, moe_chunk)


@pytest.mark.parametrize("retain", [False, True])
def test_probability_capture_restores_on_all_ranks_but_only_retains_on_leader(monkeypatch, retain):
    router = SimpleNamespace(recorded_topk_probs=torch.tensor([[0.25, 0.75], [0.5, 0.5]]))
    monkeypatch.setattr(router_utils.RouterReplayHelper, "get_micro_batch_router_list", lambda *_: [router])
    calls = []
    expected = _nested([router.recorded_topk_probs.unsqueeze(1)])

    def restore(values, input_ids, config, cp):
        calls.append(cp)
        return expected

    monkeypatch.setattr(router_utils, "restore_router_token_values", restore)
    result = []
    router_utils.merge_router_topk_probs(_nested([torch.arange(2)]), result, object(), local_cp_size=8, retain=retain)
    assert calls == [8]
    assert len(result) == int(retain)
    if retain:
        torch.testing.assert_close(result[0].values(), expected.values())


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("cp,tp", [(0, 0), (1, 0), (0, 1), (7, 1)])
def test_static_router_cache_has_one_owner_and_dcp_keeps_all_owners(monkeypatch, dynamic, cp, tp):
    from verl.workers.engine.megatron.transformer_impl import MegatronEngine

    monkeypatch.setattr(router_utils.mpu, "get_context_parallel_rank", lambda: cp)
    monkeypatch.setattr(router_utils.mpu, "get_tensor_model_parallel_rank", lambda: tp)
    engine = SimpleNamespace(engine_config=SimpleNamespace(dynamic_context_parallel=dynamic))
    assert MegatronEngine._should_retain_router_maps(engine) == (dynamic or (cp == 0 and tp == 0))
