# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

"""Routing signals must reach PPO in full, unpadded input-token order."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("megatron.core")

from verl.models.mcore.util import preprocess_thd_engine
from verl.utils.megatron import router_replay_utils as router_utils
from verl.workers.engine.megatron import transformer_impl as engine_impl


@pytest.mark.parametrize("cp_size,pp_size,tp_size", [(1, 1, 1), (1, 1, 2), (2, 1, 1), (2, 2, 1)])
@pytest.mark.parametrize("lengths", [[5, 7, 4], [8209, 8209, 8210]])
def test_regret_restores_cp_order_and_padding(monkeypatch, cp_size, pp_size, tp_size, lengths):
    mpu = engine_impl.mpu
    cp_rank = 0
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: tp_size)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: cp_size)
    monkeypatch.setattr(mpu, "get_context_parallel_rank", lambda: cp_rank)
    monkeypatch.setattr(mpu, "get_context_parallel_group", lambda: "cp")
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_world_size", lambda: pp_size)
    monkeypatch.setattr(mpu, "get_pipeline_model_parallel_group", lambda: "pp")
    monkeypatch.setattr(mpu, "get_model_parallel_group", lambda: "mp")
    monkeypatch.setattr(mpu, "is_pipeline_last_stage", lambda **kwargs: True)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda group: [0, 1])
    monkeypatch.setattr(router_utils, "device_name", "cpu")

    expected = torch.arange(sum(lengths), dtype=torch.float32) + 1
    input_ids = torch.nested.as_nested_tensor(list(expected.long().split(lengths)), layout=torch.jagged)
    features = torch.nested.as_nested_tensor(list(expected[:, None].split(lengths)), layout=torch.jagged)
    packed = []
    for cp_rank in range(cp_size):
        value, _, _ = preprocess_thd_engine(features)
        packed.append(value)

    def all_gather(outputs, value, group):
        assert group == "cp"
        torch.testing.assert_close(value, packed[cp_rank])
        for output, rank_value in zip(outputs, packed, strict=True):
            output.copy_(rank_value)

    def recv(output, src, group):
        assert src == 0 and group == "mp"
        # A peer PP stage must send full unpadded signals, even with CP=2.
        output.copy_(10 * expected)

    monkeypatch.setattr(torch.distributed, "all_gather", all_gather)
    monkeypatch.setattr(torch.distributed, "recv", recv)
    config = SimpleNamespace(fp8=None)
    engine = SimpleNamespace(tf_config=config, _pipeline_regret_last_stage_queue=[])
    for cp_rank in range(cp_size):
        local = packed[cp_rank][0].chunk(tp_size)[0]

        def gather_sp(value, local=local, rank=cp_rank, **kwargs):
            torch.testing.assert_close(value, local)
            return packed[rank][0]

        monkeypatch.setattr(router_utils, "gather_from_sequence_parallel_region", gather_sp)
        monkeypatch.setattr(engine_impl.RouterReplay, "pop_cross_layer_token_regret", lambda local=local: local[:, 0])
        engine_impl.MegatronEngine._exchange_pipeline_token_regret(engine, input_ids)
        actual = engine._pipeline_regret_last_stage_queue.pop()
        torch.testing.assert_close(actual, expected * (11 if pp_size == 2 else 1))


def test_explicit_restored_regret_is_not_gathered_twice(monkeypatch):
    monkeypatch.setattr(engine_impl.mpu, "get_pipeline_model_parallel_group", lambda: "pp")
    monkeypatch.setattr(engine_impl.mpu, "get_pipeline_model_parallel_world_size", lambda: 1)

    def unexpected_restore(*args, **kwargs):
        pytest.fail("Explicit routing-reweight signals are already restored")

    monkeypatch.setattr(engine_impl, "restore_router_token_values", unexpected_restore)
    engine = SimpleNamespace(_pipeline_regret_last_stage_queue=[])
    input_ids = torch.nested.as_nested_tensor([torch.arange(5)], layout=torch.jagged)
    signal = torch.arange(5, dtype=torch.float32)
    engine_impl.MegatronEngine._exchange_pipeline_token_regret(engine, input_ids, local_regret=signal)
    torch.testing.assert_close(engine._pipeline_regret_last_stage_queue.pop(), signal)
