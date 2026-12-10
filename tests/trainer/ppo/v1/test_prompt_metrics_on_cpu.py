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

"""Exercise the real V1 metrics method without importing GPU/runtime dependencies."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from tensordict import TensorDict

from verl import DataProto
from verl.trainer.ppo.metric_utils import compute_data_metrics, compute_trajectory_staleness_metrics


class MetricData(dict):
    def to_padded_tensor(self):
        return TensorDict({key: value.to_padded_tensor(0) for key, value in self.items()}, batch_size=[7])


@pytest.mark.parametrize("step", [1, 5])
@pytest.mark.parametrize("source", ["rollout", "colocated", "missing", "partial"])
def test_v1_prompt_metrics_fetch_and_padding(source, step):
    # Execute the production method AST, mocking only external services and
    # unrelated metrics. This catches omissions in the V1 field plumbing.
    path = Path(__file__).resolve().parents[4] / "verl/trainer/ppo/v1/trainer_base.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "PPOTrainer")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_compute_metrics")
    namespace = {
        "np": np,
        "DataProto": DataProto,
        "KVBatchMeta": object,
        "compute_trajectory_staleness_metrics": compute_trajectory_staleness_metrics,
    }
    for name in (
        "compute_moe_lb_metrics",
        "compute_timing_metrics",
        "compute_throughout_metrics",
        "compute_variance_proxy_metrics",
        "compute_spec_decode_metrics",
    ):
        namespace[name] = Mock(return_value={})
    namespace["compute_data_metrics"] = compute_data_metrics
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)

    uids = ["a", "b", "c", "a", "b", "c", "a"]
    accuracy = [1, 0, 1, 1, 0, 0, 0]  # final row is padding, not a failure for a
    if source == "partial":
        accuracy[0] = None
    extra = [{"reward_extra_info": {"acc": value}} for value in accuracy]
    if source in ("colocated", "missing"):
        extra = [{} for _ in uids]
    if source in ("rollout", "partial"):
        for row, turns in zip(extra, [2, 4, 8, 16, 32, 64, 999], strict=True):
            row["reward_extra_info"]["terminal_turns"] = turns
        if source == "partial":
            del extra[0]["reward_extra_info"]["terminal_turns"]
    scores = [1, -1, 1, 1, -1, -1, -1] if source != "missing" else [1, 0, 1, 1, 0, 0, 0]
    data = MetricData()
    for name in (
        "prompts",
        "responses",
        "response_mask",
        "values",
        "advantages",
        "returns",
        "rm_scores",
        "token_level_rewards",
    ):
        values = scores if name in ("rm_scores", "token_level_rewards") else [1] * 7
        data[name] = torch.nested.nested_tensor(
            [torch.tensor([v], dtype=torch.float32) for v in values], layout=torch.jagged
        )
    data.update(uid=np.array(uids), num_turns=np.ones(7), extra_fields=np.array(extra, dtype=object))

    def fetch(**kwargs):
        assert {"uid", "extra_fields"} <= set(kwargs["fields"])
        return data

    namespace["get_metric_data_with_optional_routed_experts"] = fetch
    namespace["tq"] = SimpleNamespace(kv_batch_get=Mock(return_value={"acc": np.array(accuracy)}))
    trainer = SimpleNamespace(
        config=OmegaConf.create({"actor_rollout_ref": {"rollout": {}, "model": {}}}),
        reward_loop_manager=SimpleNamespace(reward_loop_worker_handles=None if source == "colocated" else [object()]),
        _rollout_moe_lb_metrics_accumulator=None,
        _get_n_gpus_for_throughput=lambda: 1,
        use_critic=False,
    )
    batch = SimpleNamespace(
        keys=list(map(str, range(7))),
        partition_id="train",
        tags=[
            {"is_padding": i == 6, "min_global_steps": -99 if i == 6 else 0, "max_global_steps": 0} for i in range(7)
        ],
    )
    metrics = {}
    namespace["_compute_metrics"](trainer, batch, metrics, {}, step, 0)
    assert metrics["training/off_policy/trajectory_staleness_worst/max"] == step - 1
    assert metrics["training/off_policy/trajectory_spans/max"] == 1
    if source in ("rollout", "partial"):
        assert metrics["training/terminal_turns/max"] == 64
        assert metrics["training/terminal_turns/min"] == (4 if source == "partial" else 2)
        assert metrics["training/terminal_turns/mean"] == pytest.approx(124 / 5 if source == "partial" else 126 / 6)
    else:
        assert not any(key.startswith("training/terminal_turns/") for key in metrics)
    assert metrics["rollout/prompt_count"] == 3
    assert metrics["rollout/prompt_all_correct_count"] == (0 if source == "partial" else 1)
    assert metrics["rollout/prompt_all_incorrect_count"] == 1
    assert metrics["rollout/prompt_all_incorrect_ratio"] == pytest.approx(1 / 3)
    assert metrics["rollout/prompt_mixed_ratio"] == pytest.approx(2 / 3 if source == "partial" else 1 / 3)
    if source == "colocated":
        namespace["tq"].kv_batch_get.assert_called_once_with(
            keys=batch.keys, partition_id="train", select_fields=["acc"]
        )
