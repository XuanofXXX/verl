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

"""Execute V1's real old-logprob/update methods with CPU worker outputs."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from omegaconf import OmegaConf

from verl.trainer.ppo.logprob_decomposition import logprob_decomposition_enabled
from verl.utils.metric.utils import ROUTER_METRIC_PREFIXES, numeric_router_metric_name, reduce_metrics
from verl.utils.py_functional import list_of_dict_to_dict_of_list, rename_dict


class _Batch(SimpleNamespace):
    def __len__(self):
        return 2


class _Fields(dict):
    def select(self, *fields):
        return _Fields({key: self[key] for key in fields})

    def to_padded_tensor(self):
        return self


def _method(name, namespace):
    path = Path(__file__).resolve().parents[4] / "verl/trainer/ppo/v1/trainer_base.py"
    cls = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "PPOTrainer"
    )
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    namespace.update(
        ROUTER_METRIC_PREFIXES=ROUTER_METRIC_PREFIXES,
        numeric_router_metric_name=numeric_router_metric_name,
        KVBatchMeta=object,
        TensorDict=object,
        reduce_metrics=reduce_metrics,
        logprob_decomposition_enabled=logprob_decomposition_enabled,
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def _config():
    return OmegaConf.create(
        {
            "algorithm": {},
            "actor_rollout_ref": {
                "actor": {
                    "strategy": "megatron",
                    "megatron": {"router_replay": {"drift_metric": True}},
                    "loss_agg_mode": "token-mean",
                    "loss_scale_factor": None,
                    "ppo_mini_batch_size": 2,
                    "calculate_entropy": False,
                    "entropy_coeff": 0,
                    "ppo_epochs": 1,
                    "data_loader_seed": 42,
                    "shuffle": False,
                },
                "rollout": {"temperature": 1.0, "calculate_log_probs": True, "n": 2},
            },
        }
    )


@pytest.mark.parametrize("worker_list", [False, True])
def test_v1_old_logprob_retains_numeric_router_metrics_and_native_routes(worker_list, monkeypatch):
    def pad_metric_fields(fields):
        assert "old_native_experts" not in fields
        assert "old_router_probs" not in fields
        return fields

    monkeypatch.setattr(_Fields, "to_padded_tensor", pad_metric_fields)
    worker_metrics = {
        "router/margin_p1": [0.25],
        "router_margin_rel_p50_per_layer/layer_00": [0.5],
        "routing_drift/gate_mass_regret_mean": [0.2],
        "gate_mass_regret_per_layer/layer_00_mean": [0.3],
        "routing_drift/exact_match_acc": [0.75],
        "first_mismatch_layer/layer_00_ratio": [0.5],
        "topk_regret_mean_per_layer/layer_00": [0.4],
        "mfu": [999],
    }
    batch = _Batch(keys=["a", "b"], partition_id="train", extra_info={})
    output = _Batch(extra_info={"metrics": [worker_metrics, worker_metrics] if worker_list else worker_metrics})
    data = _Fields(
        {
            key: torch.ones(2, 3)
            for key in (
                "entropy",
                "log_probs",
                "response_mask",
                "responses",
                "rollout_log_probs",
                "old_native_experts",
            )
        }
    )
    queue = SimpleNamespace(kv_batch_get=Mock(return_value=data), kv_batch_put=Mock(return_value=batch))
    namespace = dict(
        tq=queue,
        DataProto=lambda batch: SimpleNamespace(batch=batch),
        response_from_nested=lambda values, mask: values,
        agg_loss=lambda loss_mat, **kwargs: loss_mat.mean(),
        calculate_debug_metrics=lambda data: {},
        list_of_dict_to_dict_of_list=list_of_dict_to_dict_of_list,
    )
    compute = _method("_compute_old_log_prob", namespace)
    trainer = SimpleNamespace(
        config=_config(), actor_rollout_wg=SimpleNamespace(compute_log_prob=Mock(return_value=output))
    )
    def compute_without_sampler_payload(worker_batch):
        assert set(worker_batch.extra_info["tq_exclude_fields"]) == {"sc_topk_ids", "sc_topk_logprobs"}
        return output

    trainer.actor_rollout_wg.compute_log_prob.side_effect = compute_without_sampler_payload
    metrics = {}
    assert compute(trainer, batch, metrics) is batch
    assert "tq_exclude_fields" not in batch.extra_info
    assert metrics["numeric_router/margin_p1"] == 0.25
    assert metrics["numeric_router_margin_rel_p50_per_layer/layer_00"] == 0.5
    assert metrics["routing_drift_numeric/gate_mass_regret_mean"] == 0.2
    assert metrics["numeric_gate_mass_regret_per_layer/layer_00_mean"] == 0.3
    assert metrics["routing_drift_numeric/exact_match_acc"] == 0.75
    assert metrics["numeric_first_mismatch_layer/layer_00_ratio"] == 0.5
    assert metrics["numeric_topk_regret_mean_per_layer/layer_00"] == 0.4
    assert all(key.count("/") == 1 for key in metrics)
    assert "mfu" not in metrics
    assert "old_native_experts" in queue.kv_batch_get.call_args.kwargs["select_fields"]
    assert "old_native_experts" in queue.kv_batch_put.call_args.kwargs["fields"]


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("observe", [False, True])
def test_v1_margin_route_dispatch(locked, observe):
    from copy import copy

    from verl.trainer.ppo.logprob_decomposition import sample_decomposition_sessions, token_flip_config
    from verl.utils import tensordict_utils as tu

    config = _config()
    config.actor_rollout_ref.actor.megatron.router_replay.update(
        mode="R2.5", lock_old=locked, logprob_decomposition_interval=2
    )
    config.trainer = {"v1": {"logprob_decomposition_sample_fraction": 1.0}}
    config.algorithm.rollout_correction = {"rollout_is": "token"}
    config.actor_rollout_ref.actor.clip_ratio = 0.2
    config.actor_rollout_ref.rollout.enable_rollout_routing_replay = True
    batch = _Batch(keys=["a_1_0", "b_1_0"], tags=[{}, {}], partition_id="train", extra_info={}, fields=["input_ids"])
    data = _Fields(
        {
            k: torch.ones(2, 3)
            for k in (
                "entropy",
                "log_probs",
                "response_mask",
                "responses",
                "rollout_log_probs",
                "old_native_experts",
            )
        }
    )
    queue = SimpleNamespace(kv_batch_get=Mock(return_value=data), kv_batch_put=Mock(return_value=batch))
    worker = SimpleNamespace(
        compute_log_prob=Mock(return_value=_Batch(extra_info={"metrics": {"r2_5/expert_overlap": [0.75]}})),
        update_actor=Mock(return_value={"metrics": {"mfu": [0.2]}}),
    )
    trainer = SimpleNamespace(
        config=config,
        global_steps=2 if observe else 1,
        actor_rollout_wg=worker,
        parameter_sync_step=4,
        local_trigger_step=1,
        trainer_mode="separate_async",
    )
    namespace = dict(
        copy=copy,
        torch=torch,
        tu=tu,
        sample_decomposition_sessions=sample_decomposition_sessions,
        token_flip_config=token_flip_config,
        tq=queue,
        DataProto=lambda batch: SimpleNamespace(batch=batch),
        response_from_nested=lambda values, mask: values,
        agg_loss=lambda loss_mat, **kwargs: loss_mat.mean(),
        calculate_debug_metrics=lambda data: {},
        rename_dict=rename_dict,
        is_distillation_enabled=lambda config: False,
    )
    prepare = _method("_prepare_logprob_decomposition", namespace)
    trainer._prepare_logprob_decomposition = lambda batch: prepare(trainer, batch)
    metrics = {}
    _method("_compute_old_log_prob", namespace)(trainer, batch, metrics)
    worker.compute_log_prob.assert_called_once()
    assert "routed_experts" in worker.compute_log_prob.call_args.args[0].fields
    assert worker.compute_log_prob.call_args.args[0].extra_info.get("r3_collect_old_replay", False) == observe
    assert ("old_native_experts" in queue.kv_batch_get.call_args.kwargs["select_fields"]) == (not locked)
    assert metrics["r2_5/old_expert_overlap"] == 0.75
    _method("_update_actor", namespace)(trainer, batch, metrics)
    worker.update_actor.assert_called_once()
    sent = worker.update_actor.call_args.args[0]
    assert ("r25_old_experts" if locked else "routed_experts") in sent.fields
    assert ("routed_experts" in sent.extra_info.get("tq_exclude_fields", ())) == (locked and not observe)
    assert ("r25_old_experts" in sent.fields) == locked
    assert ("r3_old_replay_log_probs" in sent.fields) == observe
    assert sent.extra_info.get("r3_native_training", False) == observe
    assert ("token_flip_config" in sent.extra_info) == observe
    if observe:
        assert "routed_experts" in sent.fields
    assert batch.fields == ["input_ids"] and "tq_exclude_fields" not in batch.extra_info


def test_v1_actor_update_keeps_requested_wandb_namespaces():
    batch = _Batch(extra_info={})
    worker_metrics = {
        "router/margin_p1": [[0.25]],
        "router_margin_rel_p50_per_layer/layer_00": [[0.5]],
        "routing_drift/gate_mass_regret_mean": [[0.2]],
        "gate_mass_regret_per_layer/layer_00_mean": [[0.3]],
        "policy_first_mismatch_layer/layer_00_ratio": [[0.5]],
        "routing_drift_policy/exact_match_acc": [[0.8]],
        "pg_loss": [[0.1]],
        "mfu": [[0.4]],
    }
    update_worker = Mock(return_value={"metrics": worker_metrics})
    trainer = SimpleNamespace(
        config=_config(), global_steps=1, actor_rollout_wg=SimpleNamespace(update_actor=update_worker)
    )
    update = _method("_update_actor", dict(rename_dict=rename_dict, is_distillation_enabled=lambda config: False))
    metrics = {}
    assert update(trainer, batch, metrics) is batch
    assert metrics["router/margin_p1"] == 0.25
    assert metrics["router_margin_rel_p50_per_layer/layer_00"] == 0.5
    assert metrics["routing_drift/gate_mass_regret_mean"] == 0.2
    assert metrics["gate_mass_regret_per_layer/layer_00_mean"] == 0.3
    assert metrics["policy_first_mismatch_layer/layer_00_ratio"] == 0.5
    assert metrics["routing_drift_policy/exact_match_acc"] == 0.8
    assert all(key.count("/") == 1 for key in metrics if key != "perf/mfu/actor")
    assert metrics["actor/pg_loss"] == 0.1
    assert metrics["perf/mfu/actor"] == 0.4
    assert not any(key.startswith(("actor/router/", "actor/routing_drift/gate_mass_regret")) for key in metrics)
    assert batch.extra_info["mini_batch_size"] == 4


def test_v1_parameter_and_hidden_metrics_reach_tensorboard_and_wandb(tmp_path, monkeypatch):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    from verl.utils.tracking import Tracking, _TensorboardAdapter

    expected = {
        f"{family}_{stat}/decoder.layers.20.mlp.router": float(index + 1)
        for index, (family, stat) in enumerate(
            (family, stat)
            for family in ("param", "grad", "update", "hidden_state")
            for stat in ("mean", "absmax", "mean_abs", "rms", "l1", "l2")
        )
    }
    output = {"metrics": {key: [[value]] for key, value in expected.items()} | {"mfu": [[0.1]]}}
    trainer = SimpleNamespace(
        config=_config(),
        global_steps=1,
        actor_rollout_wg=SimpleNamespace(update_actor=Mock(return_value=output)),
    )
    update = _method("_update_actor", dict(rename_dict=rename_dict, is_distillation_enabled=lambda config: False))
    metrics = {}
    update(trainer, _Batch(extra_info={}), metrics)
    assert expected.items() <= metrics.items()
    assert not any(
        key.startswith(("actor/param_", "actor/grad_", "actor/update_", "actor/hidden_state_")) for key in metrics
    )

    monkeypatch.setenv("TENSORBOARD_DIR", str(tmp_path))
    tracking = Tracking.__new__(Tracking)
    wandb = Mock()
    tracking.logger = {"wandb": wandb, "tensorboard": _TensorboardAdapter("test", "parameter_metrics")}
    tracking._finished = False
    tracking.log(metrics, step=17)
    tracking.finish()
    wandb.log.assert_called_once_with(data=metrics, step=17)
    events = EventAccumulator(str(tmp_path)).Reload()
    for key, value in expected.items():
        event = events.Scalars(key)[0]
        assert event.step == 17
        assert event.value == value


def test_v1_preserves_globally_reduced_drift_metrics():
    from verl.utils.megatron.router_replay_utils import format_drift_metrics

    # Counts have already been merged over TP×PP and DP×CP. Every collected
    # DP output now carries the same ratios, which V1 must not sum again.
    stats = dict(
        total=100,
        exact_match=10,
        overlap_sum=10,
        topk=1,
        mismatch_tokens=90,
        topk_regret_sum=360,
        topk_regret_sq_sum=1800,
        topk_regret_absmax=6,
        topk_regret_max=6,
        first_mismatch_tokens=90,
        first_mismatch_layer_counts={0: 90},
    )
    worker_metrics = {}
    for prefix in ("routing_drift", "routing_drift/policy"):
        worker_metrics.update({key: [value, value] for key, value in format_drift_metrics(stats, prefix).items()})
    worker_metrics["mfu"] = [[0.4]]
    trainer = SimpleNamespace(
        config=_config(),
        global_steps=1,
        actor_rollout_wg=SimpleNamespace(update_actor=Mock(return_value={"metrics": worker_metrics})),
    )
    update = _method("_update_actor", dict(rename_dict=rename_dict, is_distillation_enabled=lambda config: False))
    metrics = {}
    update(trainer, _Batch(extra_info={}), metrics)
    for prefix in ("routing_drift", "routing_drift_policy"):
        assert metrics[f"{prefix}/exact_match_acc"] == pytest.approx(0.1)
        assert metrics[f"{prefix}/topk_regret_mean"] == 4
        assert metrics[f"{prefix}/topk_regret_std"] == 2
        assert metrics[f"{prefix}/topk_regret_max"] == 6
    assert not any("first_mismatch" in key for key in metrics)
