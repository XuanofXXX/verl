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
"""Exercise offline filtering orchestration with local data and mocked model transport."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from examples.codecontests import prefilter


def record(scores):
    return {"scores": scores, "n_correct": sum(scores), "n_rollouts": len(scores)}


def test_keep_only_mixed_accuracy_questions():
    kept, counts = prefilter.summarize({0: record([0, 0]), 1: record([1, 1]), 2: record([0, 1])}, 3, 2)
    assert kept == [2]
    assert counts == {0: 1, 1: 1, 2: 1}


@pytest.mark.parametrize(
    "records,size,n",
    [
        ({0: record([0, 1])}, 2, 2),
        ({0: record([0, 0.5])}, 1, 2),
        ({0: record([0])}, 1, 2),
        ({0: {"scores": [0, 1], "n_correct": 0}}, 1, 2),
    ],
)
def test_reject_incomplete_or_inconsistent_results(records, size, n):
    with pytest.raises(ValueError):
        prefilter.summarize(records, size, n)


@pytest.fixture
def data(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    source.mkdir()
    dest.mkdir()
    rows = [
        {
            "prompt": [{"role": "user", "content": str(index)}],
            "data_source": "codecontests",
            "reward_model": {"ground_truth": "{}"},
            "extra_info": {"name": str(index)},
        }
        for index in range(3)
    ]
    for split in ("train", "valid", "test"):
        pq.write_table(pa.Table.from_pylist(rows), source / f"{split}.parquet")
    return source, dest


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True])
async def test_pipeline_filters_and_resumes_without_running_a_model(data, monkeypatch, resume):
    import ray

    from verl.experimental.agent_loop.agent_loop import AgentLoopManager
    from verl.experimental.reward_loop import RewardLoopManager
    from verl.workers.rollout.llm_server import LLMServerManager

    source, dest = data
    original = (source / "train.parquet").read_bytes()
    if resume:
        journal = {"index": 0, **record([0, 0])}
        (dest / "train.results.jsonl").write_text(json.dumps(journal) + '\n{"torn":')
    seen = []

    async def generate(batch):
        indices = batch.non_tensor_batch["index"].tolist()
        seen.extend(indices)
        scores = [
            0 if index == 0 else 1 if index == 1 else int(uid.rsplit(":", 1)[1])
            for index, uid in zip(indices, batch.non_tensor_batch["uid"], strict=True)
        ]
        return SimpleNamespace(non_tensor_batch={"acc": np.array(scores)})

    monkeypatch.setattr(ray, "init", lambda **kwargs: None)
    shutdown = Mock()
    monkeypatch.setattr(ray, "shutdown", shutdown)
    monkeypatch.setattr(LLMServerManager, "create", AsyncMock(return_value=SimpleNamespace(get_client=lambda: None)))
    monkeypatch.setattr(RewardLoopManager, "__init__", lambda self, config: None)
    monkeypatch.setattr(RewardLoopManager, "reward_loop_worker_handles", [], raising=False)
    monkeypatch.setattr(
        AgentLoopManager, "create", AsyncMock(return_value=SimpleNamespace(generate_sequences=generate))
    )
    monkeypatch.setenv("CODECONTESTS_TESTLIB", "unused-by-mocked-workers")
    config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"n": 2}}})
    await prefilter.evaluate(config, source, dest, ["train"])
    shutdown.assert_called_once()
    assert set(seen) == ({1, 2} if resume else {0, 1, 2})
    assert pq.read_table(dest / "train.parquet").to_pylist()[0]["extra_info"]["name"] == "2"
    assert pq.read_table(dest / "train.parquet").num_rows == 1
    assert (source / "train.parquet").read_bytes() == original
    for split in ("valid", "test"):
        assert (dest / f"{split}.parquet").read_bytes() == (source / f"{split}.parquet").read_bytes()
    journal = [json.loads(line) for line in (dest / "train.results.jsonl").read_text().splitlines()]
    assert len(journal) == 3
    assert json.loads((dest / "summary.json").read_text())["status"] == "complete"


def test_resume_rejects_changed_input(data, monkeypatch):
    source, dest = data
    monkeypatch.setenv("PREFILTER_SOURCE", str(source))
    monkeypatch.setenv("PREFILTER_OUTPUT", str(dest))
    monkeypatch.setenv("PREFILTER_SPLITS", "train")
    evaluate = AsyncMock()
    monkeypatch.setattr(prefilter, "evaluate", evaluate)
    config = OmegaConf.create({"actor_rollout_ref": {"rollout": {"n": 2}}})
    prefilter.main.__wrapped__(config)
    assert evaluate.await_count == 1
    (source / "train.parquet").write_bytes(b"changed input")
    with pytest.raises(ValueError, match="Resume configuration/input mismatch"):
        prefilter.main.__wrapped__(config)
    assert evaluate.await_count == 1


def test_checker_multiturn_config_composes():
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    with initialize_config_dir(config_dir=str(root / "verl/trainer/config"), version_base=None):
        config = compose(config_name="ppo_codecontests_checkers_multiturn")
    assert config.reward.custom_reward_function.path.endswith("multiturn_reward.py")
    assert config.actor_rollout_ref.rollout.agent.default_agent_loop == "codecontests_tool_agent"
