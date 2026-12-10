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

from verl.utils.megatron.router_layer_selection import resolve_rollout_layers
from verl.utils.megatron.router_replay_patch import RouterReplay, RouterReplayAction


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("hybrid", [False, True])
def test_logical_layers_across_pipeline_stages(reverse, hybrid):
    hf = SimpleNamespace(num_hidden_layers=24, model_type="bailing_hybrid")
    tf = SimpleNamespace(num_layers=48 if hybrid else 24, hybrid_layer_pattern="K-" + "KE" * 23)
    first = list(range(8))
    selected = resolve_rollout_layers(None if reverse else first, first if reverse else None, hf, tf)
    # PP/VPP chunks retain absolute layer numbers; neither EP nor TP changes these.
    for stage in range(4):
        for physical in range(stage * (tf.num_layers // 4), (stage + 1) * (tf.num_layers // 4)):
            if hybrid and physical % 2 == 0:
                continue
            logical = physical // 2 if hybrid else physical
            assert (physical in selected) == ((logical >= 8) if reverse else (logical < 8))


@pytest.mark.parametrize("rollout,naive", [([24], None), ([1, 1], None), ([True], None), ([1], [1]), ([], [])])
def test_invalid_partition(rollout, naive):
    with pytest.raises(ValueError):
        resolve_rollout_layers(rollout, naive, SimpleNamespace(num_hidden_layers=24), SimpleNamespace(num_layers=24))


def test_default_and_empty_selection():
    hf, tf = SimpleNamespace(num_hidden_layers=3), SimpleNamespace(num_layers=3)
    assert resolve_rollout_layers(None, None, hf, tf) is None
    assert resolve_rollout_layers([], None, hf, tf) == set()
    assert resolve_rollout_layers(None, [], hf, tf) == {0, 1, 2}


@pytest.mark.parametrize("native", [False, True])
def test_layer_routing_forward_recompute_and_gradients(native):
    router = RouterReplay()
    try:
        router.use_native_routing = native
        scores = torch.tensor([[0.1, 0.9], [0.8, 0.2]], requires_grad=True)
        router.set_target_indices(torch.tensor([[0], [1]]), replay_mask=torch.tensor([True, False]))

        def topk(scores, k, **kwargs):
            return torch.topk(scores, k, dim=-1)

        for action in (RouterReplayAction.REPLAY_FORWARD, RouterReplayAction.REPLAY_BACKWARD):
            router.set_router_replay_action(action)
            probs, indices = router.get_replay_topk(scores, 1, default_compute_topk=topk)
            assert indices.tolist() == ([[1], [0]] if native else [[0], [0]])
            probs.sum().backward()
        assert not router.replay_backward_list
        torch.testing.assert_close(
            scores.grad, torch.tensor([[0.0, 2.0], [2.0, 0.0]]) if native else torch.tensor([[2.0, 0.0], [2.0, 0.0]])
        )
    finally:
        RouterReplay.router_instances.remove(router)


@pytest.mark.parametrize("cp_size", [1, 2, 8])
@pytest.mark.parametrize("stage_layers", [[2, 4], [6, 8]])
def test_v1_target_assignment_after_cp_tp_scatter(monkeypatch, cp_size, stage_layers):
    from verl.utils.megatron import router_replay_utils as utils

    routers = [RouterReplay() for _ in stage_layers]
    try:
        monkeypatch.setattr(utils, "device_name", "cpu")
        monkeypatch.setattr(utils, "iter_model_routers", lambda model: zip(stage_layers, routers, strict=True))
        calls = []

        def pack(value, **kwargs):
            calls.append(kwargs["local_cp_size"])
            return value.values().unsqueeze(0)[:, ::cp_size], None, None

        monkeypatch.setattr(utils, "preprocess_thd_engine", pack)
        monkeypatch.setattr(utils, "scatter_to_sequence_parallel_region", lambda value: value[::2])
        routes = torch.arange(16 * 4).reshape(16, 4, 1).to(torch.int16)
        nested = torch.nested.as_nested_tensor([routes], layout=torch.jagged)
        tf = SimpleNamespace(fp8=None, num_layers=8, moe_layer_freq=[0, 1] * 4)
        utils.set_router_replay_data(
            nested, None, tf, model=object(), local_cp_size=cp_size, rollout_layer_indices={1, 3}
        )
        for layer, router in zip(stage_layers, routers, strict=True):
            assert router.use_native_routing == (layer > 4)
            torch.testing.assert_close(router.target_topk_idx, routes[::cp_size][::2, layer // 2 - 1].long())
        assert calls == [cp_size]
    finally:
        for router in routers:
            RouterReplay.router_instances.remove(router)
