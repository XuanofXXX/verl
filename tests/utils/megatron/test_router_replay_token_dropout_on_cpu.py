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

"""CPU unit tests for router-replay token dropout.

Covers the three layers of the token-dropout feature introduced alongside
the existing routing-regret IS (REIS):

* config validation — ``token_dropout_enabled`` is mutually exclusive with
  ``regret_is_enabled``;
* signal collection — ``RouterReplay._collect_token_signal`` produces a 0/1
  per-layer mismatch indicator in dropout mode (vs the routing regret in
  REIS mode), with sentinel rows kept at zero;
* cross-layer aggregation — ``pop_cross_layer_token_regret`` sums the
  per-layer signals, which preserves OR semantics for the 0/1 indicators:
  a token mismatching any layer yields a strictly positive sum, and the
  engine's weight construction ``weight = (signal == 0)`` then drops it.

The end-to-end Megatron forward and the PP transport are out of scope here
(covered by the e2e shell scripts); only the pure-torch patch pieces are
exercised.
"""

import pytest
import torch

from verl.utils.megatron.router_replay_patch import (
    RouterReplay,
    RouterReplayAction,
    _patched_topk_routing_with_score_function,
)
from verl.workers.config import EngineRouterReplayConfig


@pytest.fixture(autouse=True)
def _clean_router_instances():
    """RouterReplay keeps a class-level registry; isolate it per test."""
    saved = RouterReplay.router_instances
    RouterReplay.router_instances = []
    yield
    RouterReplay.router_instances = saved


# ===========================================================
# config validation
# ===========================================================


class TestTokenDropoutConfig:
    def test_dropout_and_regret_is_are_mutually_exclusive(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            EngineRouterReplayConfig(token_dropout_enabled=True, regret_is_enabled=True)

    def test_dropout_alone_is_valid(self):
        cfg = EngineRouterReplayConfig(token_dropout_enabled=True)
        assert cfg.token_dropout_enabled is True
        assert cfg.regret_is_enabled is False

    def test_defaults_keep_everything_off(self):
        cfg = EngineRouterReplayConfig()
        assert cfg.token_dropout_enabled is False
        assert cfg.regret_is_enabled is False


# ===========================================================
# per-layer signal collection
# ===========================================================


def _mismatch_scenario():
    """Three tokens, topk=2, four experts:
    * token 0 — exact set match (order swapped);
    * token 1 — set mismatch;
    * token 2 — sentinel row (all -1, no rollout route)."""
    vllm = torch.tensor([[1, 3], [0, 2], [-1, -1]], dtype=torch.int64)
    native = torch.tensor([[3, 1], [1, 2], [0, 1]], dtype=torch.int64)
    valid = torch.tensor([True, True, False])
    logits = torch.randn(3, 4)
    return vllm, native, logits, valid


class TestCollectTokenSignal:
    def test_dropout_mode_collects_mismatch_indicator(self):
        router = RouterReplay()
        router.token_dropout_mode = True
        vllm, native, logits, valid = _mismatch_scenario()
        signal = router._collect_token_signal(vllm, native, logits, valid)
        # exact set match (order-insensitive) -> 0; mismatch -> 1; sentinel -> 0
        assert signal.tolist() == [0.0, 1.0, 0.0]
        assert router._token_regret_calls[-1] is signal

    def test_regret_mode_collects_logit_gap(self):
        router = RouterReplay()
        vllm, native, logits, valid = _mismatch_scenario()
        signal = router._collect_token_signal(vllm, native, logits, valid)
        expected = logits.float().gather(1, native[:2]).sum(1) - logits.float().gather(1, vllm[:2]).sum(1)
        torch.testing.assert_close(signal[:2], expected.abs())
        assert signal[2] == 0.0

    def test_no_valid_rows_appends_zero_signal(self):
        router = RouterReplay()
        router.token_dropout_mode = True
        vllm, native, logits, _ = _mismatch_scenario()
        valid = torch.tensor([False, False, False])
        signal = router._collect_token_signal(vllm, native, logits, valid)
        assert signal.tolist() == [0.0, 0.0, 0.0]
        assert len(router._token_regret_calls) == 1

    def test_set_token_dropout_mode_toggles_all_instances(self):
        routers = [RouterReplay() for _ in range(3)]
        RouterReplay.set_token_dropout_mode(True)
        assert all(r.token_dropout_mode for r in routers)
        RouterReplay.set_token_dropout_mode(False)
        assert not any(r.token_dropout_mode for r in routers)


# ===========================================================
# cross-layer aggregation (OR semantics for dropout)
# ===========================================================


class TestCrossLayerAggregation:
    def test_dropout_signal_or_semantics_across_layers(self):
        router_a, router_b = RouterReplay(), RouterReplay()
        for r in (router_a, router_b):
            r.token_dropout_mode = True
        vllm, native, logits, valid = _mismatch_scenario()
        # token 1 mismatches both layers; token 0 matches layer 0 but
        # mismatches layer 1 (simulate by swapping its native experts).
        native_layer1 = native.clone()
        native_layer1[0] = torch.tensor([0, 1])
        router_a._collect_token_signal(vllm, native, logits, valid)
        router_b._collect_token_signal(vllm, native_layer1, logits, valid)
        total = RouterReplay.pop_cross_layer_token_regret()
        # sum > 0 on any-layer mismatch; the engine maps this to weight 0.
        weight = (total == 0).float()
        assert weight.tolist() == [0.0, 0.0, 1.0]

    def test_all_matching_layers_keep_token(self):
        router = RouterReplay()
        router.token_dropout_mode = True
        vllm, native, logits, valid = _mismatch_scenario()
        router._collect_token_signal(vllm, native, logits, valid)
        total = RouterReplay.pop_cross_layer_token_regret()
        weight = (total == 0).float()
        # token 0 matches, token 1 mismatches, token 2 is a kept sentinel
        assert weight.tolist() == [1.0, 0.0, 1.0]


# ===========================================================
# patched routing function wiring (OBSERVE path)
# ===========================================================


class TestPatchedRoutingWiring:
    def test_observe_collects_dropout_signal(self):
        """The OBSERVE branch of the patched router must append the 0/1
        mismatch signal when ``regret_collection_enabled`` is on."""
        router = RouterReplay()
        router.token_dropout_mode = True
        router.regret_collection_enabled = True
        router.router_replay_action = RouterReplayAction.OBSERVE
        router.target_topk_idx = torch.tensor([[1, 3], [0, 2], [-1, -1]], dtype=torch.int64)

        logits = torch.randn(3, 4)
        probs, routing_map = _patched_topk_routing_with_score_function(
            logits=logits,
            topk=2,
            use_pre_softmax=False,
            num_groups=None,
            group_topk=None,
            score_function="softmax",
            expert_bias=None,
            fused=False,
            router_replay=router,
            scaling_factor=None,
        )
        assert probs.shape == (3, 4)
        assert routing_map.shape == (3, 4)
        assert len(router._token_regret_calls) == 1
        signal = router._token_regret_calls[0]
        # The mismatch depends on native top-2 vs rollout top-2; both valid
        # rows must carry a binary value and the sentinel row must be 0.
        assert signal[2] == 0.0
        assert all(v in (0.0, 1.0) for v in signal[:2].tolist())

    def test_replay_forward_collects_dropout_signal_and_replays_routes(self):
        """The REPLAY_FORWARD branch must both replay the rollout routes
        (returned top_indices) and append the 0/1 mismatch signal."""
        router = RouterReplay()
        router.token_dropout_mode = True
        router.regret_collection_enabled = True
        router.router_replay_action = RouterReplayAction.REPLAY_FORWARD
        target = torch.tensor([[1, 3], [0, 2], [-1, -1]], dtype=torch.int64)
        router.target_topk_idx = target

        logits = torch.randn(3, 4)
        probs, top_indices = _patched_topk_routing_with_score_function(
            logits=logits,
            topk=2,
            use_pre_softmax=False,
            num_groups=None,
            group_topk=None,
            score_function="softmax",
            expert_bias=None,
            fused=False,
            router_replay=router,
            scaling_factor=None,
        )
        # Valid rows replay the rollout routes (the routing map marks exactly
        # the target experts); the sentinel row falls back to native top-k.
        routing_map = top_indices  # the patched fn returns (routing_probs, routing_map)
        for i in range(2):
            assert set(torch.nonzero(routing_map[i]).flatten().tolist()) == set(target[i].tolist())
        assert torch.nonzero(routing_map[2]).numel() == 2
        signal = router._token_regret_calls[0]
        assert signal[2] == 0.0
        # The signal must exactly track set equality of the replayed vs
        # native top-k on the valid rows.
        native = torch.topk(logits, k=2, dim=1).indices
        for i in range(2):
            expected = 0.0 if set(target[i].tolist()) == set(native[i].tolist()) else 1.0
            assert signal[i].item() == expected
