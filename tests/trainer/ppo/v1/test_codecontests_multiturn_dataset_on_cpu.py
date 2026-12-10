# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf

from verl.utils.dataset.rl_dataset import get_dataset_class


def test_ranked_labels_and_single_turn_validation_are_preserved(tmp_path):
    info = {"index": 42, "name": "addition"}
    public = {"inputs": ["1 2"], "outputs": ["3"], "time_limit_seconds": 1}
    annotations = dict(
        info,
        feedback_test_groups=["public_tests"],
        tools_kwargs={"run_codecontests_tests": {"create_kwargs": {"public_tests": json.dumps(public)}}},
    )
    path = tmp_path / "annotations.parquet"
    pq.write_table(pa.Table.from_pylist([{"extra_info": annotations}]), path)
    config = OmegaConf.create(
        {
            "custom_cls": {
                "path": "pkg://examples.codecontests.multiturn_dataset",
                "name": "CodeContestsMultiturnDataset",
            },
            "public_tests_path": str(path),
            "filter_overlong_prompts": False,
        }
    )
    truth = {"inputs": ["1 2", "secret"], "outputs": ["3", "hidden"], "checker": "original"}
    prompt = [{"role": "user", "content": "Original question and instructions"}]
    row = {
        "prompt": prompt,
        "data_source": "codecontests",
        "extra_info": info,
        "reward_model": {"ground_truth": json.dumps(truth)},
    }
    wrong = dict(truth, inputs=["unexpected", "secret"])
    rows = [row, dict(row, data_source="livecodebench_v6"), dict(row, reward_model={"ground_truth": json.dumps(wrong)})]
    ranked = tmp_path / "ranked.parquet"
    pq.write_table(pa.Table.from_pylist(rows), ranked)
    dataset = get_dataset_class(config)(str(ranked), None, config)
    train = dataset[0]
    assert train["raw_prompt"][0]["role"] == "system"
    assert train["raw_prompt"][1:] == prompt
    assert train["reward_model"] == row["reward_model"]
    assert train["agent_name"] == "codecontests_tool_agent"
    cases = json.loads(train["tools_kwargs"]["run_codecontests_tests"]["create_kwargs"]["public_tests"])
    assert cases == dict(public, checker="original", time_limit_seconds=10)
    val = dataset[1]
    assert val["raw_prompt"] == prompt and not val["tools_kwargs"] and "agent_name" not in val
    with pytest.raises(ValueError, match="Public tests disagree"):
        dataset[2]
