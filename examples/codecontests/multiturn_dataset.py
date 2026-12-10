# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Add public-test tools to the original ranked CodeContests rows at load time."""

import json
from functools import lru_cache

import pyarrow.parquet as pq

from examples.codecontests.prepare_data import MULTITURN_INSTRUCTION
from verl.utils.dataset.rl_dataset import RLHFDataset


@lru_cache(maxsize=1)
def _public_tests(path):
    # The ranked split has no public/private boundary. Only read explicitly
    # public payloads from the annotated split, never its reward labels.
    columns = ["extra_info.index", "extra_info.name", "extra_info.feedback_test_groups", "extra_info.tools_kwargs"]
    result = {}
    for batch in pq.ParquetFile(path).iter_batches(columns=columns, batch_size=256):
        for row in batch.to_pylist():
            info = row["extra_info"]
            key = info["index"], info["name"]
            if key in result or info["feedback_test_groups"] != ["public_tests"]:
                raise ValueError(f"Ambiguous public tests for {key}")
            result[key] = info["tools_kwargs"]["run_codecontests_tests"]["create_kwargs"]["public_tests"]
    return result


class CodeContestsMultiturnDataset(RLHFDataset):
    def __getitem__(self, item):
        row = super().__getitem__(item)
        if row["data_source"] == "livecodebench_v6":
            return row
        if row["data_source"] != "codecontests":
            raise ValueError(f"Unexpected data source {row['data_source']}")

        info = row["extra_info"]
        key = info["index"], info["name"]
        public = json.loads(_public_tests(self.config.public_tests_path)[key])
        truth = json.loads(row["reward_model"]["ground_truth"])
        n = len(public["inputs"])
        if len(public["outputs"]) != n or any(public[k] != truth[k][:n] for k in ("inputs", "outputs")):
            raise ValueError(f"Public tests disagree with the ranked problem {key}")

        # Match local_reward's per-case default. Only expose the verified public prefix.
        cases = {
            "inputs": public["inputs"],
            "outputs": public["outputs"],
            "time_limit_seconds": truth.get("time_limit_seconds") or 10,
        }
        if "checker" in truth:
            cases["checker"] = truth["checker"]
        row["tools_kwargs"] = {"run_codecontests_tests": {"create_kwargs": {"public_tests": json.dumps(cases)}}}
        row["agent_name"] = "codecontests_tool_agent"
        row["raw_prompt"] = [{"role": "system", "content": MULTITURN_INSTRUCTION}, *row["raw_prompt"]]
        return row
