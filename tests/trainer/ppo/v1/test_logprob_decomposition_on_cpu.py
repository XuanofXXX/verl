# Copyright 2026 Individual Contributor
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
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl.experimental.fully_async_policy.detach_utils import MetricsAggregator as FullyAsyncMetricsAggregator
from verl.experimental.fully_async_policy.fully_async_trainer import FullyAsyncTrainer
from verl.experimental.separation.ray_trainer import SeparateRayPPOTrainer
from verl.protocol import DataProto
from verl.trainer.ppo.logprob_decomposition import (
    _ppo_token_coefficient,
    aggregate_logprob_decomposition_metrics,
    compute_logprob_decomposition_metrics,
    logprob_decomposition_enabled,
    preupdate_logprob_metrics,
    token_flip_config,
)
from verl.trainer.ppo.ray_trainer import RayPPOTrainer
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.ppo.v1.utils import MetricsAggregator
from verl.utils import tensordict_utils as tu
from verl.workers.config.engine import EngineRouterReplayConfig
from verl.workers.engine_workers import ActorRolloutRefWorker


def _config(interval=1):
    return OmegaConf.create(
        {
            "actor_rollout_ref": {
                "actor": {
                    "strategy": "megatron",
                    "megatron": {"router_replay": {"mode": "R3", "logprob_decomposition_interval": interval}},
                    "ppo_mini_batch_size": 2,
                    "ppo_epochs": 1,
                    "data_loader_seed": 0,
                    "shuffle": False,
                    "calculate_entropy": False,
                    "entropy_coeff": 0,
                },
                "rollout": {
                    "calculate_log_probs": True,
                    "enable_rollout_routing_replay": True,
                    "temperature": 0.7,
                    "n": 1,
                },
            },
            "algorithm": {"rollout_correction": {"bypass_mode": False}},
        }
    )


def _nested(rows):
    return torch.nested.as_nested_tensor([torch.tensor(row, dtype=torch.float32) for row in rows], layout=torch.jagged)


def test_signed_terms_masks_sequence_sums_and_norms():
    # Masked NaN/Inf entries must not contaminate either aggregation level.
    mask = torch.tensor([[1, 0, 1], [1, 0, 0], [0, 0, 0]])
    old = torch.tensor([[-4.0, float("nan"), -3.0], [-2.0, 0.0, 0.0], [float("inf"), 0.0, 0.0]])
    replay = old + torch.tensor([[1.0, 0.0, -2.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    native = replay + torch.tensor([[2.0, 0.0, -1.0], [-3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rollout = old - 0.5
    metrics = compute_logprob_decomposition_metrics(native, replay, old, rollout, mask)
    prefix = "r3_logprob/routing/token"
    assert metrics[f"{prefix}/count"] == 3
    assert metrics[f"{prefix}/mean"] == pytest.approx(-2 / 3)
    assert metrics[f"{prefix}/min"] == -3
    assert metrics[f"{prefix}/max"] == 2
    assert metrics[f"{prefix}/absmax"] == 3
    assert metrics[f"{prefix}/l1"] == 6
    assert metrics[f"{prefix}/l2"] == pytest.approx(14**0.5)
    assert metrics[f"{prefix}/rms"] == pytest.approx((14 / 3) ** 0.5)
    assert metrics["r3_logprob/routing/sequence/count"] == 2
    assert metrics["r3_logprob/routing/sequence/mean"] == -1
    assert metrics["r3_logprob/system/sequence/mean"] == 0.75
    assert metrics["r3_logprob/parameter/token/mean"] == pytest.approx(2 / 3)
    assert metrics["r3_logprob/total/token/mean"] == 0.5
    assert metrics["r3_logprob/closure_absmax"] == 0


def test_empty_response_has_counts_without_invalid_reductions():
    values = torch.zeros(2, 3)
    metrics = compute_logprob_decomposition_metrics(values, values, values, values, values)
    assert len(metrics) == 10
    assert set(metrics.values()) == {0}


@pytest.mark.parametrize("field,value", [("calculate_log_probs", False), ("enable_rollout_routing_replay", False)])
def test_missing_rollout_capture_is_rejected(field, value):
    config = _config()
    config.actor_rollout_ref.rollout[field] = value
    with pytest.raises(ValueError, match="rollout"):
        logprob_decomposition_enabled(config)


def test_bypass_supports_native_and_full_r3_only_on_v1():
    config = _config(3)
    assert not logprob_decomposition_enabled(config, 2)
    assert logprob_decomposition_enabled(config, 3)
    config.algorithm.rollout_correction.bypass_mode = True
    with pytest.raises(ValueError, match="bypass_mode=false"):
        logprob_decomposition_enabled(config)
    assert logprob_decomposition_enabled(config, 3, v1=True)
    assert not logprob_decomposition_enabled(config, 2, v1=True)
    config.actor_rollout_ref.actor.megatron.router_replay.mode = "R2.5"
    with pytest.raises(ValueError, match="bypass_mode=false"):
        logprob_decomposition_enabled(config, 3, v1=True)
    config.actor_rollout_ref.actor.megatron.router_replay.mode = "disabled"
    assert logprob_decomposition_enabled(config, 3, v1=True)
    assert not logprob_decomposition_enabled(config, 2, v1=True)
    config.actor_rollout_ref.actor.megatron.router_replay.logprob_decomposition_interval = 0
    assert not logprob_decomposition_enabled(config)
    EngineRouterReplayConfig(mode="disabled", logprob_decomposition_interval=1)
    with pytest.raises(ValueError, match="R2"):
        EngineRouterReplayConfig(mode="R2", logprob_decomposition_interval=1)
    with pytest.raises(ValueError, match="nonnegative"):
        EngineRouterReplayConfig(mode="R3", logprob_decomposition_interval=-1)


@pytest.mark.parametrize("mode", ["sync", "separate_async", "colocate_async"])
def test_v1_marks_complete_sessions_before_forward(mode):
    from transfer_queue import KVBatchMeta

    keys = [f"uid_{uid}_{session}_{turn}" for uid in range(9) for session in range(16) for turn in range(2)]
    tags = [{"min_global_steps": 2, "max_global_steps": 4, "seq_len": 10} for _ in keys]
    batch = KVBatchMeta(keys=keys + ["pad"], tags=tags + [{"is_padding": True, "seq_len": 1}], partition_id="train")
    batch.extra_info["mini_batch_size"] = len(batch.keys)
    config = _config()
    config.trainer = {"n_gpus_per_node": 8, "v1": {"logprob_decomposition_sample_fraction": 0.125}}
    trainer = SimpleNamespace(
        config=config,
        global_steps=5,
        parameter_sync_step=4,
        local_trigger_step=1,
        trainer_mode=mode,
        actor_rollout_wg=SimpleNamespace(_dispatch_info={"actor": [0]}),
    )
    with patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put") as put:
        PPOTrainer._prepare_logprob_decomposition(trainer, batch)
    fields = put.call_args.kwargs["fields"]
    selected = fields["r3_sampled"][:-1].view(9, 16, 2)
    assert (selected[:, :, 0] == selected[:, :, 1]).all()
    assert (selected[:, :, 0].sum(dim=1) == 2).all()
    assert not fields["r3_sampled"][-1] and not fields["r3_real"][-1]
    assert fields["r3_versions"][0].tolist() == [2, 4]
    assert batch.extra_info.get("r3_anchor_version") == (None if mode == "sync" else 4)
    assert batch.extra_info["r3_preupdate"]


@pytest.mark.parametrize("interval,step,expected_calls", [(0, 1, 0), (2, 1, 0), (2, 2, 1)])
def test_v1_actor_selects_before_training_only_on_measured_steps(interval, step, expected_calls):
    events = []
    worker = MagicMock()
    worker.update_actor.side_effect = lambda batch: events.append("update") or {"metrics": {"mfu": [0.1]}}
    trainer = SimpleNamespace(config=_config(interval), global_steps=step, actor_rollout_wg=worker)
    trainer._prepare_logprob_decomposition = lambda batch: events.append("sample")
    PPOTrainer._update_actor(trainer, SimpleNamespace(extra_info={}), {})
    assert events == (["sample", "update"] if expected_calls else ["update"])


@pytest.mark.parametrize("mode", ["R3", "disabled", "R2.5", "R2.5-locked"])
@pytest.mark.parametrize("nested_versions", [False, True], ids=["dense", "transferqueue-jagged"])
@pytest.mark.parametrize("reweight", [False, True])
def test_preupdate_worker_reuses_training_replay_and_masks_padding(nested_versions, reweight, mode):
    from contextlib import nullcontext

    from verl.workers.engine_workers import TrainingWorker

    native_training = mode != "R3"
    locked = mode == "R2.5-locked"
    # b = 2, c = 1, d = 0. Only the first response is sampled. Native is -1, strict replay is 2.
    # The second row is stale and valid, the third is synthetic DP padding.
    versions = torch.tensor([[2, 2], [1, 2], [-1, -1]])
    if nested_versions:
        versions = torch.nested.as_nested_tensor(list(versions.unbind()), layout=torch.jagged)
    data = TensorDict(
        {
            "input_ids": _nested([[0, 1, 2], [0, 3, 4], [0, 0]]),
            "response_mask": _nested([[1, 1], [1], [1]]),
            "old_log_probs": _nested([[1, 1], [1], [99]]),
            "rollout_log_probs": _nested([[0, 0], [0], [99]]),
            "routed_experts": torch.ones(3, 1, 2, 4),
            "r3_sampled": torch.tensor([True, False, False]),
            "r3_real": torch.tensor([True, True, False]),
            "r3_versions": versions,
        },
        batch_size=[3],
    )
    tu.assign_non_tensor(data, r3_preupdate=True, r3_anchor_version=2)
    if mode.startswith("R2.5"):
        tu.assign_non_tensor(data, enable_routing_replay=True)
    if locked:
        data["r25_old_experts"] = torch.full_like(data["routed_experts"], 2)
    if native_training:
        data["r3_old_replay_log_probs"] = data["old_log_probs"]
        data["old_log_probs"] = _nested([[77, 77], [77], [77]])
        if reweight:
            data["rollout_is_weights"] = _nested([[0, 2], [1], [0]])
            data["advantages"] = _nested([[-1, -1], [-1], [-1]])
            tu.assign_non_tensor(data, token_flip_config=dict(low=0.2, high=0.2, dual=3, upper=5, lower=0.5))
        else:
            data["sc_topk_ids"] = torch.zeros(3, 1, 2, dtype=torch.long)
            data["sc_topk_logprobs"] = torch.zeros(3, 1, 2)
        tu.assign_non_tensor(data, r3_native_training=True)
    worker = object.__new__(TrainingWorker)
    worker.device_name = "cpu"
    worker.engine = MagicMock()
    worker.engine.get_data_parallel_size.return_value = 1
    worker.engine.enable_routing_reweight = reweight
    worker.engine.eval_mode.return_value = nullcontext()
    worker.engine.train_mode.return_value = nullcontext()
    worker.engine_config = SimpleNamespace(
        use_dynamic_bsz=True,
        virtual_pipeline_model_parallel_size=None,
        forward_only=False,
        max_token_len_per_gpu=32,
        infer_max_token_len_per_gpu=32,
        infer_micro_batch_size_per_gpu=1,
        micro_batch_size_per_gpu=1,
        use_fused_kernels=False,
    )
    worker.model_config = {}
    worker.loss_fn = object()
    events = []

    def native(subset, loss_function):
        if native_training:
            events.append("replay")
            assert len(subset) == 3 and "routed_experts" in subset
            assert "r25_old_experts" not in subset
            assert tu.get_non_tensor_data(subset, "logprob_decomposition_route", None) == "replay"
            assert loss_function is None and tu.get_non_tensor_data(subset, "enable_routing_replay", False)
            assert "rollout_is_weights" not in subset and "old_log_probs" not in subset
            assert "sc_topk_ids" not in subset and "sc_topk_logprobs" not in subset
            return {"model_output": {"log_probs": _nested([[2, 2, 99], [99, 2, 99], [99, 99]])}}
        events.append("native")
        assert len(subset) == 1
        assert loss_function is None
        assert ("routed_experts" in subset) == reweight
        assert "old_log_probs" not in subset
        assert tu.get_non_tensor_data(subset, "enable_routing_replay", True) is False
        return {"model_output": {"log_probs": _nested([[-1, -1, 99]]).bfloat16()}}

    def train(batch, loss_function):
        events.append("train")
        assert len(batch) == 3
        assert ("routed_experts" in batch) == (not locked)
        assert "old_log_probs" in batch
        if locked:
            assert torch.all(batch["r25_old_experts"] == 2)
        if native_training:
            assert tu.get_non_tensor_data(batch, "enable_routing_replay", False) == mode.startswith("R2.5")
            assert tu.get_non_tensor_data(batch, "logprob_decomposition_route", None) is None
            assert batch["old_log_probs"].values().tolist() == [77] * 4
            if reweight:
                assert batch["rollout_is_weights"].values().tolist() == [0, 2, 1, 0]
            else:
                assert "sc_topk_ids" in batch and "sc_topk_logprobs" in batch
                assert "rollout_is_weights" not in batch
            return {"model_output": {"log_probs": _nested([[-1, -1, 99], [99, -1, 99], [-1, 99]])}, "metrics": {}}
        return {"model_output": {"log_probs": _nested([[2, 2, 99], [99, 2, 99], [99, 99]])}, "metrics": {}}

    worker.engine.infer_batch.side_effect = native
    worker.engine.train_batch.side_effect = train
    worker._postprocess_output = MagicMock(
        side_effect=lambda output, **kwargs: tu.get_tensordict({}, {"metrics": output["metrics"]})
    )
    train_batch = TrainingWorker.train_batch
    while hasattr(train_batch, "__wrapped__"):
        train_batch = train_batch.__wrapped__
    result = train_batch(worker, data)["metrics"]
    assert events == ["replay" if native_training else "native", "train"]
    if native_training and reweight:
        assert result["token_flip/n_tokens"] == result["token_flip/off_to_on_count"] == 3
        assert result["token_flip/native_coeff_l1"] == 0
    else:
        assert "token_flip/n_tokens" not in result
    assert not any(k.startswith(("r3_logprob/staleness_ratio/", "r3_logprob/staleness_diff/")) for k in result)
    expected_old = 77 - 1 if native_training else 0
    assert result["r3_logprob/routing_old/token/count"] == 2
    assert result["r3_logprob/routing_old/token/mean"] == expected_old
    assert result["r3_logprob/routing_old/sequence/mean"] == 2 * expected_old
    for level in ("token", "sequence"):
        assert result[f"r3_logprob/policy_update_log_ratio/{level}/mean"] == pytest.approx(
            result[f"r3_logprob/routing/{level}/mean"]
            + result[f"r3_logprob/parameter/{level}/mean"]
            - result[f"r3_logprob/routing_old/{level}/mean"]
        )
    prefix = "r3_logprob/policy_update_ratio/token/"
    if native_training:
        assert result[prefix + "count"] == 3  # includes unsampled and zero-IS-weight tokens
        assert result[prefix + "mean_log_ratio"] == -78  # native -1 minus native old 77
        assert result[prefix + "mean"] == pytest.approx(np.exp(-78), abs=0)
        assert result[prefix + "rms"] == pytest.approx(np.exp(-78), abs=0)
        assert result["r3_logprob/staleness_log_diff/token/rms"] == 78
        assert (
            result["r3_logprob/policy_update_log_ratio/token/count"] == result["r3_logprob/parameter/token/count"] == 2
        )
        assert result["r3_logprob/policy_update_log_ratio/token/mean"] == -78
        assert result["r3_logprob/policy_update_log_ratio/sequence/rms"] == 156
    else:
        assert result["r3_logprob/native_minus_replay/token/mean"] == -3
        assert result["r3_logprob/routing/token/rms"] == 0
        assert result["r3_logprob/total/token/mean"] == 2
        assert result[prefix + "mean_log_ratio"] == 1  # actual R3 new 2 minus actual R3 old 1
        assert result["r3_logprob/staleness_log_diff/token/count"] == 3
        assert result["r3_logprob/policy_update_log_ratio/token/count"] == 2
        assert result["r3_logprob/policy_update_log_ratio/token/rms"] == result["r3_logprob/parameter/token/rms"] == 1
    worker._postprocess_output.assert_called_once()
    assert not worker._postprocess_output.call_args.kwargs["forward_only"]
    assert result["r3_logprob/replay_residual/token/count"] == 3
    assert result["r3_logprob/replay_residual/token/mean"] == 2
    assert result["r3_logprob/system/token/count"] == 2
    assert result["r3_logprob/async_stale_system_diff/token/count"] == 1
    assert result["r3_logprob/routing/token/count"] == 2
    cross = {k.split("/")[-1]: v for k, v in result.items() if k.startswith("r3_logprob/cross/")}
    expected_r = -3 if native_training else 0
    assert cross == dict(
        n_tokens=2,
        invalid_tokens=0,
        sum_r2=2 * expected_r**2,
        sum_s2=2,
        sum_h2=2,
        sum_rs=2 * expected_r,
        sum_rh=2 * expected_r,
        sum_sh=2,
        sum_total2=2 * (expected_r + 2) ** 2,
    )
    agg = MetricsAggregator()
    for _ in range(4):
        agg.add_step_metrics(result, sample_count=3)
    merged = agg.get_aggregated_metrics()
    assert merged["r3_logprob/cross/sum_rs"] == 8 * expected_r
    assert merged["r3_logprob/staleness_log_diff/token/count"] == 12
    assert merged["r3_logprob/policy_update_log_ratio/token/count"] == 8
    if not native_training:
        assert merged["r3_logprob/native_minus_replay/token/mean"] == -3
    assert merged["r3_logprob/replay_residual/token/count"] == 12
    assert merged["r3_logprob/routing/token/count"] == 8
    assert merged["r3_logprob/routing_old/token/count"] == 8
    assert merged["r3_logprob/routing_old/token/rms"] == abs(expected_old)


@pytest.mark.parametrize("record_system,anchor", [(True, None), (True, 2), (False, 2)])
@pytest.mark.parametrize("has_samples", [True, False])
def test_ragged_preupdate_matches_dense_metrics(record_system, anchor, has_samples):
    # Empty, interrupted, masked and DP padding rows. Include a valid nonfinite
    # score to exercise the cross sums' joint finite mask independently of norms.
    masks = _nested([[1, 0, 1, 1, 0], [], [0, 1, 1], [1, 1], [0], [1]])
    sampled = torch.tensor([True, True, True, True, False, False]) & has_samples
    real = torch.tensor([True, True, True, True, True, False])
    versions = [[2, 2], [2, 2], [1, 2], [-1, -1], [1, 1], [1, 1]]
    rng = torch.Generator().manual_seed(42)

    def scores():
        return torch.nested.as_nested_tensor(
            [torch.randn(m.shape, generator=rng) for m in masks.unbind()], layout=torch.jagged
        )

    a, b, c, d = (scores() for _ in range(4))
    a.unbind()[0][1] = float("nan")
    c.unbind()[2][2] = float("inf")
    # The model emits a shifted score per input token. Use varying prompt lengths.
    full = torch.nested.as_nested_tensor(
        [torch.cat((torch.zeros(i), row, torch.tensor([99.0]))) for i, row in enumerate(b.unbind())],
        layout=torch.jagged,
    )
    data = TensorDict(
        dict(
            response_mask=masks,
            r3_sampled=sampled,
            r3_real=real,
            r3_versions=torch.tensor(versions),
            old_log_probs=c,
            rollout_log_probs=d,
        ),
        batch_size=[len(real)],
    )
    tu.assign_non_tensor(data, r3_anchor_version=anchor, r3_record_system=record_system)
    # The trailing row is native DP alignment filler. A shard with no real
    # samples can also return this row after taking part in a peer's forward.
    native = torch.nested.as_nested_tensor(
        [row for row, take in zip(a.unbind(), sampled, strict=True) if take] + [torch.zeros(9)], layout=torch.jagged
    )
    actual = preupdate_logprob_metrics(data, native, full)
    expected = compute_logprob_decomposition_metrics(
        *(x.to_padded_tensor(0) for x in (b, b, c, d)),
        masks.to_padded_tensor(0).bool() & real[:, None],
        sampled_rows=sampled,
        training_old_log_probs=c.to_padded_tensor(0),
        old_policy_version=anchor,
        rollout_version_bounds=versions,
    )
    if not record_system:
        expected = {
            k: v
            for k, v in expected.items()
            if not k.startswith(("r3_logprob/system/", "r3_logprob/async_stale_system_diff/"))
        }
    # Independently check the historical native counterfactual on the sampled rows.
    valid = masks.to_padded_tensor(0).bool() & (sampled & real)[:, None]
    probe_terms = compute_logprob_decomposition_metrics(*(x.to_padded_tensor(0) for x in (a, b, c, d)), valid)
    expected.update(
        {k.replace("/routing/", "/native_minus_replay/"): v for k, v in probe_terms.items() if "/routing/" in k}
    )
    separate = ("r3_logprob/policy_update_", "r3_logprob/staleness_log_diff/")
    assert {k: v for k, v in actual.items() if not k.startswith(separate)} == pytest.approx(expected, nan_ok=True)


def test_token_flip_coefficient_matches_vanilla_backward():
    from verl.trainer.ppo.core_algos import compute_policy_loss_vanilla

    # Include both signs, asymmetric clip endpoints, dual-clip ties and safety saturation.
    ratios = torch.tensor([[0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 1e-12]]).repeat(2, 1)
    new = ratios.log().requires_grad_()
    advantage = torch.ones_like(new)
    advantage[1] = -2
    weight = torch.full_like(new, 0.7)
    weight[0, 2] = 0
    actor = OmegaConf.create(dict(clip_ratio=0.2, clip_ratio_low=0.25, clip_ratio_high=0.5, global_batch_info={}))
    loss, _ = compute_policy_loss_vanilla(
        torch.zeros_like(new),
        new,
        advantage,
        torch.ones_like(new),
        loss_agg_mode="token-sum",
        config=actor,
        rollout_is_weights=weight,
    )
    expected = torch.autograd.grad(loss, new)[0]
    actual = _ppo_token_coefficient(new.detach(), advantage, weight, dict(low=0.25, high=0.5, dual=3.0))
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("threshold", [2.0, "0.5_5.0"])
def test_native_token_flip_pools_counts_and_coefficients(threshold):
    from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_weights

    config = _config()
    config.actor_rollout_ref.actor.clip_ratio = 0.2
    config.algorithm.rollout_correction.update(rollout_is="token", rollout_is_threshold=threshold)
    cfg = token_flip_config(config)

    def shard(old, new, replay_old, replay_new, adv, mask, real=True):
        old, new, replay_old, replay_new = [torch.tensor([x]).float().log() for x in (old, new, replay_old, replay_new)]
        weight, _ = compute_rollout_correction_weights(old, torch.ones_like(old), rollout_is_threshold=threshold)
        data = TensorDict(
            dict(
                response_mask=_nested([mask]),
                old_log_probs=old,
                rollout_log_probs=torch.zeros_like(old),
                r3_old_replay_log_probs=replay_old,
                advantages=torch.tensor([adv]).float(),
                rollout_is_weights=weight,
                r3_real=torch.tensor([real]),
                r3_sampled=torch.tensor([False]),
            ),
            batch_size=[1],
        )
        full = _nested([new[0].tolist() + [99.0]])
        before = data.clone()
        tu.assign_non_tensor(data, token_flip_config=cfg, r3_record_system=False)
        out = preupdate_logprob_metrics(data, None, full, diagnostic_replay=replay_new)
        for key in before.keys():
            actual, expected = data[key], before[key]
            if actual.is_nested:
                actual, expected = actual.values(), expected.values()
            torch.testing.assert_close(actual, expected, equal_nan=True)
        return out

    # First token crosses the positive PPO bound at unchanged new/rollout.
    # Second comes back from PPO clipping. Third changes only its IS weight.
    parts = [
        shard([1, 1, 1], [1, 2, 1], [0.8, 1, 1], [1, 1, 1], [1, 1, 0], [1, 1, 1]),
        shard([1, 1, 1], [1, 1, 1], [8, 1, 1], [8, float("nan"), 1], [2, 1, 1], [1, 1, 0]),
        shard([1], [1], [1], [2], [1], [1], real=False),
    ]
    agg = MetricsAggregator()
    for part in parts:
        dp = aggregate_logprob_decomposition_metrics({key: [value] for key, value in part.items()})
        agg.add_step_metrics(dp, sample_count=1)
    out = agg.get_aggregated_metrics()
    assert out["token_flip/n_tokens"] == 3
    assert out["token_flip/invalid_tokens"] == out["token_flip/zero_adv_tokens"] == 1
    assert out["token_flip/on_to_off_rate"] == pytest.approx((2 if isinstance(threshold, str) else 1) / 3)
    assert out["token_flip/off_to_on_rate"] == pytest.approx(1 / 3)
    assert out["token_flip/coeff_relative_l1"] == pytest.approx(4 / 3)
    assert out["token_flip/i_mean"] == pytest.approx((np.log(0.8) + np.log(2)) / 3)
    assert out["token_flip/i_rms"] == pytest.approx(np.sqrt((np.log(0.8) ** 2 + np.log(2) ** 2) / 3))


def test_native_policy_update_matches_parameter_when_routes_agree():
    # The unsampled row changes drastically. Neither paired log difference should include it.
    old = _nested([[-2, -2, -2], [-3], [-5]])
    new = _nested([[-1, -99, -3], [-3], [-1]])
    data = TensorDict(
        dict(
            response_mask=_nested([[1, 0, 1], [1], [1]]),
            old_log_probs=old,
            r3_old_replay_log_probs=old,
            rollout_log_probs=old,
            r3_real=torch.ones(3, dtype=torch.bool),
            r3_sampled=torch.tensor([True, True, False]),
        ),
        batch_size=[3],
    )
    full = _nested([row.tolist() + [0] for row in new.unbind()])
    metrics = preupdate_logprob_metrics(data, None, full, diagnostic_replay=new)
    unchanged = preupdate_logprob_metrics(
        data, None, _nested([row.tolist() + [0] for row in old.unbind()]), diagnostic_replay=old
    )
    prefix = "r3_logprob/policy_update_log_ratio/"
    assert unchanged[prefix + "token/rms"] == 0
    assert unchanged["r3_logprob/policy_update_ratio/token/rms"] == pytest.approx(1)
    assert metrics[prefix + "token/rms"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics[prefix + "sequence/rms"] == 0  # signed changes cancel within the first row
    assert metrics["r3_logprob/staleness_log_diff/token/count"] == 4
    agg = MetricsAggregator()
    for batch in (metrics, unchanged):
        agg.add_step_metrics(batch, sample_count=3)
    merged = agg.get_aggregated_metrics()
    assert merged[prefix + "token/rms"] == pytest.approx(np.sqrt(1 / 3))
    for name, value in merged.items():
        if name.startswith("r3_logprob/parameter/"):
            assert merged[name.replace("/parameter/", "/policy_update_log_ratio/")] == pytest.approx(value)


def test_native_policy_update_ratios_pool_tokens_and_response_products():
    def compute(log_e, masks, real):
        replay = _nested([[0.0] * len(row) for row in masks])
        data = TensorDict(
            dict(
                response_mask=_nested(masks),
                old_log_probs=replay,
                rollout_log_probs=replay,
                r3_old_replay_log_probs=replay,
                r3_real=torch.tensor(real),
                r3_sampled=torch.zeros(len(real)).bool(),
            ),
            batch_size=[len(real)],
        )
        full = _nested([row + [99.0] for row in log_e])
        return preupdate_logprob_metrics(data, None, full, diagnostic_replay=replay)

    nan = float("nan")
    shards = [
        compute([[np.log(2), nan, np.log(3)], [100.0]], [[1, 0, 1], [1]], [True, False]),
        compute([[0.0], [np.log(0.5), nan]], [[1], [1, 1]], [True, True]),
        compute([[100.0]], [[0]], [True]),
    ]
    agg = MetricsAggregator()
    for metrics in shards:
        agg.add_step_metrics(metrics, sample_count=1)
    values = agg.get_aggregated_metrics()
    prefix = "r3_logprob/policy_update_ratio/"
    assert values[prefix + "token/count"] == 4
    assert values[prefix + "token/invalid_count"] == 1
    assert values[prefix + "token/mean"] == pytest.approx((2 + 3 + 1 + 0.5) / 4)
    assert values[prefix + "token/mean_log_ratio"] == pytest.approx(np.log(3) / 4)
    ratios = np.array([2, 3, 1, 0.5])
    logs = np.log(ratios)
    assert values[prefix + "token/rms"] == pytest.approx(np.sqrt(np.mean(ratios**2)))
    log_prefix = "r3_logprob/staleness_log_diff/"
    assert values[log_prefix + "token/rms"] == pytest.approx(np.sqrt(np.mean(logs**2)))
    assert values[log_prefix + "token/std"] == pytest.approx(logs.std())
    assert values[log_prefix + "token/absmean"] == pytest.approx(np.abs(logs).mean())
    assert values[log_prefix + "token/l2"] == pytest.approx(np.linalg.norm(logs))
    assert values[log_prefix + "sequence/rms"] == pytest.approx(np.log(6) / np.sqrt(2))
    assert values["r3_logprob/policy_update_log_ratio/token/count"] == 0
    assert values[prefix + "sequence/count"] == 2
    assert values[prefix + "sequence/invalid_count"] == 1
    assert values[prefix + "sequence/mean"] == pytest.approx((2 * 3 + 1) / 2)
    # Keep a usable log-space statistic even if a sequence product exceeds FP64.
    extreme = compute([[400.0, 400.0]], [[1, 1]], [True])
    assert extreme[prefix + "sequence/log_mean_ratio"] == 800
    assert extreme[prefix + "sequence/mean"] == float("inf")
    assert extreme[prefix + "sequence/log_rms_ratio"] == 800
    assert extreme[log_prefix + "sequence/rms"] == 800
    assert extreme[prefix + "token/rms"] == pytest.approx(np.exp(400))


def test_worker_pools_dp_shards_and_epochs_once():
    from contextlib import nullcontext

    from verl.workers.engine_workers import TrainingWorker

    worker = SimpleNamespace(engine=MagicMock(), profiler=MagicMock())
    worker.engine.get_data_parallel_rank.return_value = 0
    worker.engine.get_data_parallel_size.return_value = 2
    worker.engine.train_mode.return_value = nullcontext()
    worker.engine.is_mp_src_rank_with_outputs.return_value = True
    # Simulate the DP all-gather from _postprocess_output: rank 0 has no sampled
    # sessions. Both ranks still contribute to replay_residual on every exposure.
    first_epoch = []

    def train(data):
        record_system = tu.get_non_tensor_data(data, "r3_record_system", None)
        first_epoch.append(record_system)
        shards = {}
        for rank in range(2):
            b = torch.tensor([[2.0 + rank]])
            stats = compute_logprob_decomposition_metrics(
                b + 1,
                b,
                b - 1,
                b - 2,
                torch.ones_like(b),
                sampled_rows=torch.tensor([rank == 1]),
                old_policy_version=2,
                rollout_version_bounds=[(rank + 1, rank + 1)],
            )
            for key, val in stats.items():
                if not record_system and key.startswith(("r3_logprob/system/", "r3_logprob/async_stale_system_diff/")):
                    continue
                shards.setdefault(key, []).append(val)
        return tu.get_tensordict({}, {"metrics": shards})

    worker.train_batch = train
    data = TensorDict({"row": torch.tensor([1, 2])}, batch_size=[2])
    tu.assign_non_tensor(
        data, r3_preupdate=True, mini_batch_size=2, epochs=2, seed=0, dataloader_kwargs={"shuffle": True}
    )
    result = TrainingWorker.train_mini_batch(worker, data)["metrics"]
    assert first_epoch == [True, True, False, False]
    assert result["r3_logprob/replay_residual/token/count"] == 8
    assert result["r3_logprob/system/token/count"] == 2
    assert result["r3_logprob/async_stale_system_diff/token/count"] == 2
    assert result["r3_logprob/cross/sum_rs"] == result["r3_logprob/cross/n_tokens"] == 4


def test_dataproto_r3_aligns_actual_old_with_shifted_training_scores():
    from verl.trainer.ppo.logprob_decomposition import response_log_probs_cpu

    # Left-padded prompts, right-padded responses, and a masked token inside a valid response.
    data = TensorDict(
        {
            "prompts": torch.tensor([[1, 2], [0, 3]]),
            "responses": torch.tensor([[4, 5, 0], [6, 7, 8]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [0, 1, 1, 1, 1]]),
            "response_mask": torch.tensor([[1, 0, 0], [1, 0, 1]]),
            "old_log_probs": torch.tensor([[-2, 99, 99], [-1, 99, -1]]),
            "rollout_log_probs": torch.tensor([[-2, 99, 99], [-2, 99, -8]]),
            "r3_sampled": torch.tensor([True, True]),
            "r3_real": torch.tensor([True, True]),
        },
        batch_size=[2],
    )
    trained = _nested([[99, -1, 77, 99], [-3, 77, -5, 99]])
    native = response_log_probs_cpu(_nested([[99, -8, 77, 99], [-10, 77, -12, 99]]), data)
    metrics = preupdate_logprob_metrics(data, native, trained)
    assert metrics["r3_logprob/routing/token/rms"] == 0
    assert metrics["r3_logprob/native_minus_replay/token/mean"] == -7
    assert metrics["r3_logprob/total/token/mean"] == 1
    assert metrics["r3_logprob/staleness_log_diff/token/count"] == 3
    assert metrics["r3_logprob/staleness_log_diff/token/mean"] == pytest.approx((1 - 2 - 4) / 3)
    assert metrics["r3_logprob/policy_update_log_ratio/sequence/mean"] == (1 - 6) / 2


@pytest.mark.parametrize("fully_async", [False, True])
def test_dataproto_trainer_measures_training_output_before_update(fully_async):
    config = _config()
    config.actor_rollout_ref.rollout.multi_turn = {"enable": False}
    batch = DataProto.from_dict(
        tensors={
            "input_ids": torch.tensor([[9, 8, 7, 6]]),
            "position_ids": torch.tensor([[0, 1, 2, 3]]),
            "attention_mask": torch.ones(1, 4, dtype=torch.long),
            "prompts": torch.tensor([[9, 8]]),
            "responses": torch.tensor([[7, 6]]),
            "response_mask": torch.ones(1, 2),
            "old_log_probs": torch.tensor([[-5.0, -4.0]]),
            "rollout_log_probs": torch.tensor([[-5.5, -4.5]]),
        }
    )
    events = []

    def update(data):
        events.append("update")
        assert tu.get_non_tensor_data(data, "r3_preupdate", False)
        assert data["r3_real"].tolist() == data["r3_sampled"].tolist() == [True]
        trained = _nested([[999.0, -3.0, -2.0, 999.0]])
        probe = torch.tensor([[-2.0, -1.0]])
        metrics = preupdate_logprob_metrics(data, probe, trained)
        return tu.get_tensordict({}, {"metrics": {**metrics, "mfu": [0.1]}})

    worker = SimpleNamespace(update_actor=update)
    trainer = SimpleNamespace(config=config, global_steps=1, actor_rollout_wg=worker)
    if fully_async:
        cls = FullyAsyncTrainer.__ray_metadata__.modified_class
        trainer = cls.__new__(cls)
        trainer.config = config
        trainer.global_steps = 10
        trainer.current_param_version = 2
        trainer.local_trigger_step = 2
        trainer.actor_rollout_wg = MagicMock()
        batch.non_tensor_batch.update(min_global_steps=np.array([1]), max_global_steps=np.array([1]))
        with patch.object(SeparateRayPPOTrainer, "_compute_old_log_prob"):
            trainer._compute_old_log_prob(batch)
        assert batch.meta_info["old_policy_version"] == 2
        trainer.actor_rollout_wg = worker
    output = RayPPOTrainer._update_actor(trainer, batch)
    assert events == ["update"]
    metrics = output.meta_info["metrics"]
    assert metrics["r3_logprob/routing/token/mean"] == 0
    assert metrics["r3_logprob/native_minus_replay/token/mean"] == 1
    assert metrics["r3_logprob/staleness_log_diff/token/mean"] == 2
    assert metrics["r3_logprob/total/token/mean"] == 2.5
    assert metrics["r3_logprob/parameter/token/mean"] == 2
    if fully_async:
        assert metrics["r3_logprob/system/token/count"] == 0
        assert "r3_logprob/system/token/mean" not in metrics
        assert metrics["r3_logprob/async_stale_system_diff/token/mean"] == 0.5
    else:
        assert metrics["r3_logprob/system/token/mean"] == 0.5


@pytest.mark.parametrize("fully_async", [False, True])
def test_async_system_groups_pool_counts_and_norms_across_local_updates(fully_async):
    # Fresh, stale, mixed, unknown, padding-only, fresh, stale. Unequal response
    # lengths and empty local groups expose accidental averaging of local RMS.
    bounds = [(2, 2), (0, 0), (0, 2), (None, 2), (1, 1), (2, 2), (1, 1)]
    mask = torch.tensor([[1, 1], [1, 0], [1, 1], [1, 0], [0, 0], [0, 1], [1, 1]])
    old = torch.tensor([[1, 3], [7, 0], [-2, 4], [99, 0], [0, 0], [0, -6], [0, 8]], dtype=torch.float32)
    zeros = torch.zeros_like(old)

    def compute(rows):
        return compute_logprob_decomposition_metrics(
            old[rows],
            old[rows],
            old[rows],
            zeros[rows],
            mask[rows],
            old_policy_version=2,
            rollout_version_bounds=bounds[rows],
        )

    aggregator = FullyAsyncMetricsAggregator(total_gpus=8) if fully_async else MetricsAggregator()
    for rows in (slice(0, 1), slice(1, 5), slice(5, 7)):
        aggregator.add_step_metrics(compute(rows), sample_count=rows.stop - rows.start)
    logged = aggregator.get_aggregated_metrics()
    for name, indices in (("system", [0, 5]), ("async_stale_system_diff", [1, 2, 6])):
        # Compare each cohort's logged token and sequence stats to a direct reduction.
        expected = compute_logprob_decomposition_metrics(
            old[indices], old[indices], old[indices], zeros[indices], mask[indices]
        )
        for key, value in expected.items():
            if key.startswith("r3_logprob/system/"):
                assert logged[key.replace("/system/", f"/{name}/")] == pytest.approx(value)


@pytest.mark.parametrize("route,expected", [(None, True), ("native", False), ("replay", True)])
def test_worker_route_override_reaches_inference(route, expected):
    # Bypass RPC/profiler wrappers while exercising the routing decorator and
    # actual compute_log_prob body. R3 normally forces replay on this endpoint.
    compute = ActorRolloutRefWorker.compute_log_prob
    while compute.__wrapped__.__name__ == "compute_log_prob" and hasattr(compute.__wrapped__, "__wrapped__"):
        compute = compute.__wrapped__
    worker = SimpleNamespace(enable_routing_replay=True, enable_routing_observation=True, actor=MagicMock())
    worker.actor.infer_batch.return_value = None
    data = TensorDict({"routed_experts": torch.zeros(1, 1, 1, dtype=torch.long)}, batch_size=[1])
    if route is not None:
        tu.assign_non_tensor(data, logprob_decomposition_route=route)
    compute(worker, data)
    assert tu.get_non_tensor_data(data, "enable_routing_replay", default=None) == expected
    assert tu.get_non_tensor_data(data, "observe_routing_drift", default=False) == (route is None)


@pytest.mark.parametrize("mode", ["disabled", "R2.5"])
def test_native_training_keeps_separate_anchor_and_dispatch_order(mode):
    from transfer_queue import KVBatchMeta

    config = _config(3)
    config.actor_rollout_ref.actor.clip_ratio = 0.2
    config.algorithm.rollout_correction.update(rollout_is="token", rollout_is_threshold="0.5_5.0")
    config.actor_rollout_ref.actor.megatron.router_replay.mode = mode
    assert logprob_decomposition_enabled(config, 3, v1=True)
    assert not logprob_decomposition_enabled(config, 2, v1=True)
    with pytest.raises(ValueError, match="V1"):
        logprob_decomposition_enabled(config, 3)
    config.trainer = {"v1": {"logprob_decomposition_sample_fraction": 1.0}}
    batch = KVBatchMeta(keys=["a_1_0", "b_1_0"], tags=[{}, {}], partition_id="train", fields=["old_log_probs"])
    trainer = SimpleNamespace(
        config=config, global_steps=3, parameter_sync_step=4, local_trigger_step=1, trainer_mode="separate_async"
    )
    with patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put"):
        PPOTrainer._prepare_logprob_decomposition(trainer, batch)
    assert batch.keys == ["a_1_0", "b_1_0"]
    assert batch.extra_info["r3_anchor_version"] == 2 and batch.extra_info["r3_native_training"]
    assert batch.extra_info["token_flip_config"]["lower"] == 0.5
    assert {"old_log_probs", "r3_old_replay_log_probs", "routed_experts"} <= set(batch.fields)

    compute = ActorRolloutRefWorker.compute_log_prob
    while hasattr(compute, "__wrapped__"):
        compute = compute.__wrapped__
    data = TensorDict({"routed_experts": torch.zeros(2, 1)}, batch_size=[2])
    tu.assign_non_tensor(data, r3_collect_old_replay=True)
    worker = SimpleNamespace(actor=MagicMock())
    native, replay = _nested([[-1.0], [-2.0]]), _nested([[-3.0], [-4.0]])
    worker.actor.infer_batch.return_value = TensorDict({"log_probs": native}, batch_size=[2])
    worker.actor._infer_diagnostic_log_probs.return_value = replay
    output = compute(worker, data)
    torch.testing.assert_close(output["log_probs"].values(), native.values())
    torch.testing.assert_close(output["r3_old_replay_log_probs"].values(), replay.values())


def test_replay_residual_combines_tokens_before_norms():
    # parameter=[2,-2], system=[-1,1] cancel partially. Adding component
    # RMS values would give 3, whereas the actual residual RMS is 1.
    rollout = torch.tensor([[-5.0, -5.0, float("nan")]])
    old = torch.tensor([[-6.0, -4.0, float("nan")]])
    replay = torch.tensor([[-4.0, -6.0, float("nan")]])
    native = torch.tensor([[-3.0, -7.0, float("nan")]])
    mask = torch.tensor([[1, 1, 0]])
    metrics = compute_logprob_decomposition_metrics(native, replay, old, rollout, mask)
    prefix = "r3_logprob/replay_residual"
    assert metrics[f"{prefix}/token/mean"] == 0
    assert metrics[f"{prefix}/token/absmean"] == 1
    assert metrics[f"{prefix}/token/rms"] == 1
    assert metrics[f"{prefix}/sequence/count"] == 1
    assert metrics[f"{prefix}/sequence/rms"] == 0
    assert metrics["r3_logprob/total/token/rms"] == 2
    assert metrics["r3_logprob/closure_absmax"] == 0


@pytest.mark.parametrize("field", ["rollout_layers", "naive_layers"])
def test_layer_selective_decomposition_rejected(field):
    config = _config()
    config.actor_rollout_ref.actor.megatron.router_replay[field] = [0, 1]
    with pytest.raises(ValueError, match="layer-selective"):
        logprob_decomposition_enabled(config)
    with pytest.raises(ValueError, match="layer-selective"):
        EngineRouterReplayConfig(mode="R3", logprob_decomposition_interval=1, **{field: [0, 1]})


def test_v1_hybrid_bypass_uses_rollout_anchor_without_actor_inference():
    config = _config(0)
    config.actor_rollout_ref.actor.megatron.router_replay.rollout_layers = list(range(8))
    config.algorithm.rollout_correction.bypass_mode = True
    trainer = SimpleNamespace(config=config, actor_rollout_wg=MagicMock())
    batch = SimpleNamespace(keys=["sample"], partition_id="test", extra_info={})
    rollout_probs = _nested([[-1.0, -2.0]])
    data = {"rollout_log_probs": rollout_probs}
    with (
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get", return_value=data),
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put") as put,
    ):
        assert PPOTrainer._compute_old_log_prob(trainer, batch, metrics={}) is batch
    trainer.actor_rollout_wg.compute_log_prob.assert_not_called()
    assert put.call_args.kwargs["fields"]["old_log_probs"] is rollout_probs
    assert not logprob_decomposition_enabled(config, 1)


@pytest.mark.parametrize("dp_size,prompts", [(4, 8), (6, 9)])
@pytest.mark.parametrize("rebalance", [True, False])
def test_sampled_native_dispatch_preserves_keys_and_optimizer_batch(dp_size, prompts, rebalance):
    from transfer_queue import KVBatchMeta

    from verl.trainer.ppo.logprob_decomposition import sample_decomposition_sessions

    keys = [f"p_{p}_{i}_0" for p in range(prompts) for i in range(16)]
    tags = [{"seq_len": 1000 + (i % 16) * 900, "row": i} for i in range(len(keys))]
    batch = KVBatchMeta(keys=keys.copy(), tags=tags, partition_id="train", extra_info={"mini_batch_size": len(keys)})
    cfg = _config()
    cfg.trainer = {
        "n_gpus_per_node": 8,
        "v1": {
            "logprob_decomposition_sample_fraction": 0.125,
        },
    }
    if not rebalance:
        cfg.trainer.v1.r3_balance_sampled_rows = False
    cfg.actor_rollout_ref.actor.ppo_mini_batch_size = prompts
    cfg.actor_rollout_ref.rollout.n = 16
    mapping = [dp for dp in range(dp_size) for _ in range(4)]
    trainer = SimpleNamespace(
        config=cfg,
        global_steps=1,
        local_trigger_step=0,
        parameter_sync_step=4,
        trainer_mode="separate_async",
        actor_rollout_wg=MagicMock(_dispatch_info={"actor": mapping}),
    )
    trainer._prepare_logprob_decomposition = lambda value: PPOTrainer._prepare_logprob_decomposition(trainer, value)
    trainer.actor_rollout_wg.update_actor.return_value = {"metrics": {"mfu": [0.1]}}
    with patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put") as put:
        assert PPOTrainer._update_actor(trainer, batch, {}) is batch
    dispatch = trainer.actor_rollout_wg.update_actor.call_args.args[0]
    mask = put.call_args.kwargs["fields"]["r3_sampled"].tolist()
    assert mask == sample_decomposition_sessions(keys, tags, 0.125, 4)
    selected = {k for k, take in zip(put.call_args.kwargs["keys"], mask, strict=True) if take}
    assert len(selected) == 2 * prompts
    assert batch.keys == keys and "r3_balance_label" not in batch.extra_info
    assert sorted(dispatch.keys) == sorted(keys)
    assert all(keys[tag["row"]] == key for key, tag in zip(dispatch.keys, dispatch.tags, strict=True))
    assert dispatch.extra_info["r3_preupdate"] and dispatch.extra_info["r3_anchor_version"] == 0
    chunks = dispatch.chunk(dp_size)
    if not rebalance:
        assert "r3_balance_label" not in dispatch.extra_info
        for old, new in zip(batch.chunk(dp_size), chunks, strict=True):
            assert new.keys == old.keys
            assert new.tags == old.tags
        return
    counts = [len(selected.intersection(chunk.keys)) for chunk in chunks]
    assert counts == [2 * prompts // dp_size] * dp_size
    assert [sum(counts[i : i + 2]) for i in range(0, dp_size, 2)] == ([8, 8] if dp_size == 4 else [6, 6, 6])
    assert all(chunk.extra_info["r3_balance_label"] == "step=1 local=0" for chunk in chunks)


def test_balance_long_and_short_samples_and_full_shards():
    from verl.trainer.ppo.logprob_decomposition import balance_sampled_rows

    lengths = ([16000] * 8 + [1000] * 8) * 8
    sampled = [i < 16 for i in range(128)]
    shards = balance_sampled_rows(lengths, sampled, [0, 1, 2, 3], 2)
    for shard in shards:
        assert len(shard) == 32
        assert sum(lengths[i] for i in shard if sampled[i]) == 34000
        assert sum(lengths[i] for i in shard) == 272000


def test_balance_sparse_multiturn_and_padding():
    from verl.trainer.ppo.logprob_decomposition import balance_sampled_rows, sample_decomposition_sessions

    keys = ["a_0_0", "a_0_1", "b_0_0", "pad"]
    mask = sample_decomposition_sessions(keys, [{}, {}, {}, {"is_padding": True}], 1.0, 1)
    assert mask == [True, True, True, False]
    for selected in (mask, [False] * 4, [True] * 4, [True, False, False, False]):
        shards = balance_sampled_rows([300, 200, 100, 1], selected, [0, 1, 0, 1], 2)
        assert sorted(sum(shards, [])) == list(range(4))
        assert [len(s) for s in shards] == [2, 2]


def test_r3_profile_preserves_forward_and_removes_hooks(monkeypatch, capsys):
    from verl.utils.megatron import r3_profile

    monkeypatch.setenv("VERL_R3_PROFILE", "1")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 2)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.experts = torch.nn.Identity()
    engine = SimpleNamespace(
        module=[model], tf_config=SimpleNamespace(pipeline_model_parallel_size=1), get_data_parallel_rank=lambda: 1
    )
    batches = iter([{"input_ids": _nested([[1, 2], [3]])}, {"input_ids": _nested([[4]])}])

    def forward(iterator, module):
        return module.mlp.experts(next(iterator)["input_ids"].values())

    with r3_profile.profile_schedule(engine, forward, "step=1", True, ep_rank=2) as traced:
        assert traced(batches, model).tolist() == [1, 2, 3]
        assert traced(batches, model).tolist() == [4]
    assert not model.mlp.experts._forward_pre_hooks
    output = capsys.readouterr().out
    assert "sum_len_sq=5" in output and "expert_rows=3" in output and "expert_rows=1" in output


def test_deferred_cuda_timings_do_not_wait(monkeypatch, capsys):
    from collections import deque

    from verl.utils.megatron import r3_profile

    start, forward, end = MagicMock(), MagicMock(), MagicMock()
    end.query.side_effect = [False, True]
    start.elapsed_time.return_value = 3.5
    forward.elapsed_time.return_value = 6.25
    pending = deque([("micro=0", start, forward, end)])
    monkeypatch.setattr(r3_profile, "_pending", pending)
    r3_profile._report_ready()
    assert pending and not capsys.readouterr().out
    r3_profile._report_ready()
    assert not pending
    assert "cuda_forward_ms=3.50 cuda_tail_ms=6.25" in capsys.readouterr().out
    end.synchronize.assert_not_called()


def test_balancing_keeps_multiple_optimizer_batches_in_place():
    from transfer_queue import KVBatchMeta

    cfg = _config()
    cfg.trainer = {"v1": {"logprob_decomposition_sample_fraction": 0.125}}
    trainer = SimpleNamespace(
        config=cfg, global_steps=1, local_trigger_step=0, parameter_sync_step=4, trainer_mode="sync"
    )
    keys = [f"p_{i}_0" for i in range(32)]
    batch = KVBatchMeta(
        keys=keys.copy(), tags=[{} for _ in keys], partition_id="train", extra_info={"mini_batch_size": 16}
    )
    with patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put"):
        PPOTrainer._prepare_logprob_decomposition(trainer, batch)
    assert batch.keys == keys and "r3_balance_label" not in batch.extra_info


@pytest.mark.parametrize("interval", [0, 1])
def test_v1_actor_capture_selects_update_independently_of_decomposition(interval):
    worker = MagicMock()
    worker.update_actor.side_effect = lambda batch: {"metrics": {"mfu": [0.1]}}
    trainer = SimpleNamespace(
        config=_config(interval),
        actor_rollout_wg=worker,
        actor_nsys_target=(5, 1),
        _prepare_logprob_decomposition=lambda batch: None,
    )
    for step, local, expected in [(1, 1, None), (5, 0, None), (5, 1, "step=5 local=1"), (6, 1, None)]:
        trainer.global_steps = step
        trainer.local_trigger_step = local
        PPOTrainer._update_actor(trainer, SimpleNamespace(extra_info={}), {})
        assert worker.update_actor.call_args.args[0].extra_info.get("actor_nsys_label") == expected


def test_v1_step_logs_r3_logprob_per_local_trigger_step():
    from transfer_queue import KVBatchMeta

    from verl.trainer.ppo.logprob_decomposition import extract_local_step_logprob_metrics

    assert extract_local_step_logprob_metrics({"actor/pg_loss": 0.1}, 0) == {}

    def _run_step(sync_steps: int):
        per_local = [
            {
                "r3_logprob/cross/n_tokens": 100.0 + 10.0 * k,
                "r3_logprob/cross/invalid_tokens": 0.0,
                "r3_logprob/cross/sum_r2": 0.0,
                "r3_logprob/cross/sum_s2": 0.01 * (k + 1),
                "r3_logprob/cross/sum_h2": 0.04,
                "r3_logprob/cross/sum_total2": 0.05 + 0.01 * k,
                "r3_logprob/cross/sum_rs": 0.0,
                "r3_logprob/cross/sum_rh": 0.0,
                "r3_logprob/cross/sum_sh": -0.005 * (k + 1),
                "r3_logprob/parameter/token/count": 100.0 + 10.0 * k,
                "r3_logprob/parameter/token/mean": 0.0,
                "r3_logprob/parameter/token/std": 0.01 * (k + 1),
                "r3_logprob/parameter/token/absmean": 0.005 * (k + 1),
                "r3_logprob/parameter/token/rms": 0.01 * (k + 1),
                "r3_logprob/parameter/token/min": -0.02,
                "r3_logprob/parameter/token/max": 0.02,
                "r3_logprob/parameter/token/absmax": 0.02,
                "r3_logprob/parameter/token/l1": 1.0,
                "r3_logprob/parameter/token/l2": 0.1,
                "r3_logprob/parameter/sequence/count": 4.0,
                "r3_logprob/parameter/sequence/mean": 0.0,
                "r3_logprob/parameter/sequence/std": 0.1,
                "r3_logprob/parameter/sequence/absmean": 0.1,
                "r3_logprob/parameter/sequence/rms": 0.1,
                "r3_logprob/parameter/sequence/min": -0.1,
                "r3_logprob/parameter/sequence/max": 0.1,
                "r3_logprob/parameter/sequence/absmax": 0.1,
                "r3_logprob/parameter/sequence/l1": 0.4,
                "r3_logprob/parameter/sequence/l2": 0.2,
                "r3_logprob/policy_update_log_ratio/token/count": 100.0 + 10.0 * k,
                "r3_logprob/policy_update_log_ratio/token/mean": 0.0,
                "r3_logprob/policy_update_log_ratio/token/std": 0.02 * (k + 1),
                "r3_logprob/policy_update_log_ratio/token/absmean": 0.01 * (k + 1),
                "r3_logprob/policy_update_log_ratio/token/rms": 0.02 * (k + 1),
                "r3_logprob/policy_update_log_ratio/token/min": -0.03,
                "r3_logprob/policy_update_log_ratio/token/max": 0.03,
                "r3_logprob/policy_update_log_ratio/token/absmax": 0.03,
                "r3_logprob/policy_update_log_ratio/token/l1": 1.0,
                "r3_logprob/policy_update_log_ratio/token/l2": 0.2,
                "r3_logprob/policy_update_log_ratio/sequence/count": 4.0,
                "r3_logprob/policy_update_log_ratio/sequence/mean": 0.0,
                "r3_logprob/policy_update_log_ratio/sequence/std": 0.2,
                "r3_logprob/policy_update_log_ratio/sequence/absmean": 0.2,
                "r3_logprob/policy_update_log_ratio/sequence/rms": 0.2,
                "r3_logprob/policy_update_log_ratio/sequence/min": -0.2,
                "r3_logprob/policy_update_log_ratio/sequence/max": 0.2,
                "r3_logprob/policy_update_log_ratio/sequence/absmax": 0.2,
                "r3_logprob/policy_update_log_ratio/sequence/l1": 0.8,
                "r3_logprob/policy_update_log_ratio/sequence/l2": 0.4,
                "r3_logprob/system/token/count": 50.0 if k == 0 else 0.0,
                **({"r3_logprob/system/token/rms": 0.017} if k == 0 else {}),
                "r3_logprob/system/token/mean": 0.0,
                "r3_logprob/system/token/std": 0.017,
                "r3_logprob/system/token/absmean": 0.01,
                "r3_logprob/system/token/min": -0.05,
                "r3_logprob/system/token/max": 0.05,
                "r3_logprob/system/token/absmax": 0.05,
                "r3_logprob/system/token/l1": 0.5,
                "r3_logprob/system/token/l2": 0.12,
                "r3_logprob/system/sequence/count": 2.0 if k == 0 else 0.0,
                **({"r3_logprob/system/sequence/rms": 0.2} if k == 0 else {}),
                "r3_logprob/system/sequence/mean": 0.0,
                "r3_logprob/system/sequence/std": 0.2,
                "r3_logprob/system/sequence/absmean": 0.2,
                "r3_logprob/system/sequence/min": -0.2,
                "r3_logprob/system/sequence/max": 0.2,
                "r3_logprob/system/sequence/absmax": 0.2,
                "r3_logprob/system/sequence/l1": 0.4,
                "r3_logprob/system/sequence/l2": 0.28,
                "r3_logprob/async_stale_system_diff/token/count": 100.0,
                "r3_logprob/async_stale_system_diff/token/rms": 0.018,
                "r3_logprob/async_stale_system_diff/token/mean": 0.0,
                "r3_logprob/async_stale_system_diff/token/std": 0.018,
                "r3_logprob/async_stale_system_diff/token/absmean": 0.01,
                "r3_logprob/async_stale_system_diff/token/min": -0.05,
                "r3_logprob/async_stale_system_diff/token/max": 0.05,
                "r3_logprob/async_stale_system_diff/token/absmax": 0.05,
                "r3_logprob/async_stale_system_diff/token/l1": 1.0,
                "r3_logprob/async_stale_system_diff/token/l2": 0.18,
                "r3_logprob/async_stale_system_diff/sequence/count": 4.0,
                "r3_logprob/async_stale_system_diff/sequence/rms": 0.3,
                "r3_logprob/async_stale_system_diff/sequence/mean": 0.0,
                "r3_logprob/async_stale_system_diff/sequence/std": 0.3,
                "r3_logprob/async_stale_system_diff/sequence/absmean": 0.3,
                "r3_logprob/async_stale_system_diff/sequence/min": -0.3,
                "r3_logprob/async_stale_system_diff/sequence/max": 0.3,
                "r3_logprob/async_stale_system_diff/sequence/absmax": 0.3,
                "r3_logprob/async_stale_system_diff/sequence/l1": 1.2,
                "r3_logprob/async_stale_system_diff/sequence/l2": 0.6,
            }
            for k in range(sync_steps)
        ]
        for local in per_local:
            local.update(
                {
                    key.replace("/parameter/", "/routing_old/"): value
                    for key, value in local.items()
                    if key.startswith("r3_logprob/parameter/")
                }
            )
        # Remove per-stat fields when count == 0 to match real preupdate_logprob_metrics output.
        for k in range(1, sync_steps):
            for level in ("token", "sequence"):
                for stat in ("mean", "std", "absmean", "min", "max", "absmax", "l1", "l2"):
                    per_local[k].pop(f"r3_logprob/system/{level}/{stat}", None)

        trainer = SimpleNamespace(
            config=OmegaConf.create({"data": {"train_batch_size": 4 * sync_steps}}),
            parameter_sync_step=sync_steps,
            precompute_old_log_probs=False,
            prepare_step=lambda: {},
            _prepare_local_batch=lambda i, timing_raw, sample_bsz: (
                KVBatchMeta(keys=[f"k_{i}"], tags=[{"is_padding": False}], partition_id="train"),
                {},
            ),
            _update_local_batch=lambda batch, iter_metrics, timing_raw: (
                iter_metrics.update(per_local[trainer.local_trigger_step]) or batch
            ),
        )
        metrics = {}
        PPOTrainer.step(trainer, metrics, {})
        return metrics

    metrics_4 = _run_step(4)
    for k in range(4):
        assert metrics_4[f"r3_logprob/local_step/{k}/parameter/token/rms"] == pytest.approx(0.01 * (k + 1))
        assert metrics_4[f"r3_logprob/local_step/{k}/routing_old/token/rms"] == pytest.approx(0.01 * (k + 1))
        assert metrics_4[f"r3_logprob/local_step/{k}/policy_update_log_ratio/token/rms"] == pytest.approx(
            0.02 * (k + 1)
        )
        assert metrics_4[f"r3_logprob/local_step/{k}/cross/sum_s2"] == pytest.approx(0.01 * (k + 1))
        assert metrics_4[f"r3_logprob/local_step/{k}/cross/sum_sh"] == pytest.approx(-0.005 * (k + 1))
    assert metrics_4["r3_logprob/local_step/0/system/token/count"] == 50.0
    assert metrics_4["r3_logprob/local_step/0/system/token/rms"] == pytest.approx(0.017)
    assert metrics_4["r3_logprob/local_step/1/system/token/count"] == 0.0
    assert "r3_logprob/local_step/1/system/token/rms" not in metrics_4
    assert sum(metrics_4[f"r3_logprob/local_step/{k}/cross/sum_s2"] for k in range(4)) == pytest.approx(
        metrics_4["r3_logprob/cross/sum_s2"]
    )
    assert sum(metrics_4[f"r3_logprob/local_step/{k}/cross/n_tokens"] for k in range(4)) == pytest.approx(
        metrics_4["r3_logprob/cross/n_tokens"]
    )

    metrics_1 = _run_step(1)
    assert not any(key.startswith("r3_logprob/local_step/") for key in metrics_1)
    assert metrics_1["r3_logprob/cross/sum_s2"] == pytest.approx(0.01)


def test_aggregate_ignores_nested_local_step_keys():
    pooled = aggregate_logprob_decomposition_metrics(
        {
            "r3_logprob/cross/n_tokens": [10.0],
            "r3_logprob/cross/sum_s2": [0.1],
            "r3_logprob/local_step/0/system/token/count": [5.0],
            "r3_logprob/parameter/token/count": [10.0],
            "r3_logprob/parameter/token/mean": [0.0],
            "r3_logprob/parameter/token/std": [0.1],
            "r3_logprob/parameter/token/absmean": [0.1],
            "r3_logprob/parameter/token/rms": [0.1],
            "r3_logprob/parameter/token/min": [-0.1],
            "r3_logprob/parameter/token/max": [0.1],
            "r3_logprob/parameter/token/absmax": [0.1],
            "r3_logprob/parameter/token/l1": [1.0],
            "r3_logprob/parameter/token/l2": [0.3],
            "r3_logprob/parameter/sequence/count": [2.0],
            "r3_logprob/parameter/sequence/mean": [0.0],
            "r3_logprob/parameter/sequence/std": [0.1],
            "r3_logprob/parameter/sequence/absmean": [0.1],
            "r3_logprob/parameter/sequence/rms": [0.1],
            "r3_logprob/parameter/sequence/min": [-0.1],
            "r3_logprob/parameter/sequence/max": [0.1],
            "r3_logprob/parameter/sequence/absmax": [0.1],
            "r3_logprob/parameter/sequence/l1": [0.2],
            "r3_logprob/parameter/sequence/l2": [0.14],
        }
    )
    assert pooled["r3_logprob/parameter/token/rms"] == pytest.approx(0.1)
    assert "r3_logprob/local_step/token/count" not in pooled


@pytest.mark.parametrize("mode", ["disabled", "R3"])
def test_bypass_separates_diagnostic_anchors_from_ppo_denominator(mode):
    from transfer_queue import KVBatchMeta

    config = _config()
    config.actor_rollout_ref.actor.megatron.router_replay.mode = mode
    r3 = mode == "R3"
    config.algorithm.rollout_correction.update(bypass_mode=True, rollout_is="token")
    config.trainer = {"v1": {"logprob_decomposition_sample_fraction": 1.0, "r3_balance_sampled_rows": False}}
    batch = KVBatchMeta(keys=["a_1_0"], tags=[{}], partition_id="train", fields=["response_mask"])
    trainer = SimpleNamespace(
        config=config,
        global_steps=3,
        parameter_sync_step=2,
        local_trigger_step=1,
        trainer_mode="separate_async",
        actor_rollout_wg=MagicMock(),
    )
    rollout = _nested([[-9.0]])
    with (
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_get", return_value={"rollout_log_probs": rollout}),
        patch("verl.trainer.ppo.v1.trainer_base.tq.kv_batch_put") as put,
    ):
        PPOTrainer._compute_old_log_prob(trainer, batch, {})
        assert put.call_args.kwargs["fields"]["old_log_probs"] is rollout
        probe = trainer.actor_rollout_wg.compute_log_prob.call_args.args[0]
        assert probe.extra_info["r3_collect_bypass_anchors"] and "routed_experts" in probe.fields
        assert "r3_collect_bypass_anchors" not in batch.extra_info
        PPOTrainer._prepare_logprob_decomposition(trainer, batch)
        sampling = put.call_args.kwargs["fields"]

    assert batch.extra_info["r3_bypass"] and "token_flip_config" not in batch.extra_info
    anchors = {"r3_old_replay_log_probs"}
    if not r3:
        anchors.add("r3_old_native_log_probs")
    assert anchors | {"old_log_probs", "routed_experts"} <= set(batch.fields)
    assert ("r3_old_native_log_probs" in batch.fields) == (not r3)
    assert batch.extra_info.get("r3_native_training", False) == (not r3)
    compute = ActorRolloutRefWorker.compute_log_prob
    while hasattr(compute, "__wrapped__"):
        compute = compute.__wrapped__
    from verl.workers.engine_workers import TrainingWorker

    actor = object.__new__(TrainingWorker)
    actor.device_name = "cpu"

    routes = []

    def infer(probe, *, r3_response_only):
        assert r3_response_only and not tu.get_non_tensor_data(probe, "compute_loss", True)
        replay = tu.get_non_tensor_data(probe, "enable_routing_replay", None)
        routes.append(replay)
        assert ("routed_experts" in probe) == replay
        assert tu.get_non_tensor_data(probe, "logprob_decomposition_route", None) == ("replay" if replay else "native")
        torch.rand(1)
        return {"log_probs": _nested([[-7.0 if replay else -5.0]])}

    actor._infer_batch = infer
    inputs = TensorDict({"routed_experts": torch.zeros(1, 1)}, batch_size=[1])
    tu.assign_non_tensor(inputs, r3_collect_bypass_anchors=True)
    rng = torch.random.get_rng_state()
    data = compute(SimpleNamespace(actor=actor, enable_routing_replay=r3), inputs)
    assert torch.equal(rng, torch.random.get_rng_state())
    assert routes == ([True] if r3 else [False, True])
    assert set(data.keys()) == anchors
    data.update(sampling)
    data.update(dict(response_mask=_nested([[1.0]]), old_log_probs=rollout, rollout_log_probs=rollout))
    tu.assign_non_tensor(data, r3_bypass=True)
    if r3:
        metrics = preupdate_logprob_metrics(data, _nested([[-2.0]]), _nested([[-3.0, 0.0]]))
        expected = dict(routing=0, parameter=4, system=2, total=6, staleness_log_diff=4, native_minus_replay=1)
    else:
        metrics = preupdate_logprob_metrics(data, None, _nested([[-2.0, 0.0]]), diagnostic_replay=_nested([[-3.0]]))
        expected = dict(routing=1, parameter=4, system=2, total=7, staleness_log_diff=3)
    for key, value in expected.items():
        assert metrics[f"r3_logprob/{key}/token/mean"] == value
    assert data["old_log_probs"].values().item() == -9
