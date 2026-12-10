# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl.utils.megatron import grad_finalize as grad


@pytest.mark.parametrize("pp_size,local_tokens", [(1, 3), (1, 0), (2, 3), (1, None)])
def test_token_normalization(monkeypatch, pp_size, local_tokens):
    """Exercise the installed MCore finalizer with CPU tensors and simulated collectives."""
    pytest.importorskip("megatron.core")
    core = importlib.import_module("megatron.core.distributed.finalize_model_grads")
    monkeypatch.setenv("VERL_GRAD_TRACE", "0")
    config = SimpleNamespace(timers=None, moe_router_enable_expert_bias=False)
    monkeypatch.setattr(core, "get_model_config", lambda model: config)
    for name in (
        "_allreduce_conditional_embedding_grads",
        "_allreduce_non_tensor_model_parallel_grads",
        "_allreduce_word_embedding_grads",
        "_allreduce_position_embedding_grads",
        "reset_model_temporary_tensors",
    ):
        monkeypatch.setattr(core, name, Mock())
    groups = SimpleNamespace(pp=object(), dp_cp=object(), tp=object(), embd=None, pos_embd=None)
    monkeypatch.setattr(core, "get_pp_last_rank", lambda group: 1)
    monkeypatch.setattr(grad.dist, "get_world_size", lambda group: pp_size)
    broadcast = Mock()
    reduce = Mock(side_effect=lambda value, group: value.mul_(2))
    monkeypatch.setattr(grad.dist, "broadcast", broadcast)
    monkeypatch.setattr(grad.dist, "all_reduce", reduce)
    chunks = [Mock(), Mock()]
    tokens = torch.tensor(local_tokens) if local_tokens is not None else None
    grad.finalize_model_grads(chunks, tokens, pg_collection=groups, force_all_reduce=True)
    for chunk in chunks:
        chunk.finish_grad_sync.assert_called_once_with(force_all_reduce=True)
        if tokens is None:
            chunk.scale_gradients.assert_not_called()
        else:
            chunk.scale_gradients.assert_called_once()
            assert chunk.scale_gradients.call_args.args[0].item() == pytest.approx(1 / max(2 * local_tokens, 1))
    if pp_size == 1 or tokens is None:
        broadcast.assert_not_called()
    else:
        broadcast.assert_called_once_with(tokens, src=1, group=groups.pp)
    if tokens is None:
        reduce.assert_not_called()
    else:
        reduce.assert_called_once_with(tokens, group=groups.dp_cp)


@pytest.mark.parametrize("sync", [False, True])
def test_rank_trace(monkeypatch, capsys, sync):
    monkeypatch.setenv("VERL_GRAD_TRACE", "1")
    monkeypatch.setenv("VERL_GRAD_TRACE_SYNC", str(int(sync)))
    monkeypatch.setattr(grad.dist, "get_rank", lambda: 7)
    stream = Mock()
    stream.query.return_value = False
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    finish = grad.trace_finish_grad_sync(lambda force_all_reduce: force_all_reduce)
    assert finish(force_all_reduce=True)
    output = capsys.readouterr().out
    assert "rank=7 finish_grad_sync begin" in output
    assert "finish_grad_sync returned elapsed=" in output
    assert stream.synchronize.call_count == int(sync)
    assert ("stream_wait done" if sync else "current_stream_ready=False") in output


def test_trace_cuda_tail_defers_stage_waits(monkeypatch, capsys):
    origin, end = Mock(), Mock()
    origin.elapsed_time.return_value = 21000
    monkeypatch.setattr(grad, "time", Mock(monotonic=Mock(return_value=1.0)))
    monkeypatch.setattr(grad.dist, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Event", Mock(side_effect=[origin, end]))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda.nvtx, "range", lambda name: grad.nullcontext())
    monkeypatch.setenv("VERL_GRAD_TRACE", "0")
    with grad.trace_cuda_tail():
        with grad.trace_stage("schedule"):
            pass
        end.synchronize.assert_not_called()
    end.synchronize.assert_called_once()
    assert "schedule stream_tail_s=21.0000" in capsys.readouterr().out
    with grad.trace_stage("outside"):
        pass
