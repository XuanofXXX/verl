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

from unittest.mock import AsyncMock

import numpy as np
import pytest

from verl import DataProto
from verl.experimental.fully_async_policy.detach_utils import MetricsAggregator
from verl.experimental.fully_async_policy.fully_async_trainer import FullyAsyncTrainer


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [0, 5])
async def test_dequeue_reports_model_version_staleness(version):
    cls = FullyAsyncTrainer.__ray_metadata__.modified_class
    trainer = cls.__new__(cls)
    trainer.current_param_version = version
    trainer.global_steps = version * 4 + 1
    trainer.stale_trajectory_processed = 0
    trainer.metrics = {}
    trainer.timing_raw = {}
    from omegaconf import OmegaConf

    trainer.config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"temperature": 1.0}}})
    oldest = [0, 0, version]
    newest = [0, version, version]
    batch = DataProto.from_dict(
        non_tensors={"min_global_steps": np.array(oldest), "max_global_steps": np.array(newest)},
        meta_info={"trajectory_param_versions": newest, "fully_async/partial/max_partial_span": version},
    )
    trainer._get_samples_from_queue = AsyncMock(return_value=(0, batch))

    assert await trainer._fit_generate() is batch
    metrics = trainer.metrics
    prefix = "training/off_policy/"
    assert metrics[prefix + "trajectory_staleness_worst/max"] == version
    assert metrics[prefix + "trajectory_staleness_worst/mean"] == pytest.approx(2 * version / 3)
    assert metrics[prefix + "trajectory_staleness_worst/min"] == 0
    assert metrics[prefix + "trajectory_staleness/max"] == version
    assert metrics[prefix + "trajectory_staleness/mean"] == pytest.approx(version / 3)
    assert metrics[prefix + "trajectory_staleness/min"] == 0
    assert metrics[prefix + "trajectory_spans/max"] == version + 1
    assert metrics[prefix + "trajectory_spans/mean"] == pytest.approx((version + 3) / 3)
    assert metrics[prefix + "trajectory_spans/min"] == 1
    assert metrics["fully_async/count/stale_trajectory_processed"] == int(version > 0)
    assert metrics["fully_async/partial/max_partial_span"] == version


def test_sync_cycle_preserves_worst_age_and_weights_means():
    aggregator = MetricsAggregator(total_gpus=8)
    for value, count in [(6, 1), (2, 3)]:
        aggregator.add_step_metrics(
            {
                f"training/off_policy/{name}/{stat}": value
                for name in ("trajectory_spans", "trajectory_staleness", "trajectory_staleness_worst")
                for stat in ("mean", "max", "min")
            },
            sample_count=count,
        )
    metrics = aggregator.get_aggregated_metrics()
    for name in ("trajectory_spans", "trajectory_staleness", "trajectory_staleness_worst"):
        assert metrics[f"training/off_policy/{name}/max"] == 6
        assert metrics[f"training/off_policy/{name}/min"] == 2
        assert metrics[f"training/off_policy/{name}/mean"] == 3
