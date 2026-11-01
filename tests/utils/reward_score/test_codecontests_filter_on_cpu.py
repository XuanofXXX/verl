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

import json

import pytest

from examples.bytedance_codecontests.filter_tests import filter_record
from examples.bytedance_codecontests.prepare_data import convert_problem
from tests.utils.reward_score.test_codecontestsplus_on_cpu import CHECKER, compiler, problem  # noqa: F401

VALIDATOR = r"""
#include "testlib.h"
int main(int argc, char **argv) {
    registerValidation(argc, argv);
    inf.readInt(1, 3, "n");
    inf.readEof();
}
"""


def record(multi_turn=True):
    return convert_problem(problem(), "train", 0, {("Codeforces", "123_A"): CHECKER}, multi_turn=multi_turn)


def test_filter_preserves_split_and_public_hidden_boundary(compiler):  # noqa: F811
    row = record()
    original = json.dumps(row)
    filtered, report = filter_record(row, VALIDATOR)
    assert json.dumps(row) == original
    truth = json.loads(filtered["reward_model"]["ground_truth"])
    info = filtered["extra_info"]
    public = json.loads(info["tools_kwargs"]["run_codecontests_tests"]["create_kwargs"]["public_tests"])
    assert info["split"] == "train" and info["num_tests"] == 2
    assert info["test_counts"] == dict(public_tests=1, private_tests=1, generated_tests=0)
    assert public["inputs"] == ["2"] and public["outputs"] == ["1 2"]
    assert truth["outputs"] == ["1 2", "100 101 102"]
    assert report["removed"][0]["group"] == "generated_tests"
    assert "validator" in report["removed"][0]["reason"]


def test_filter_rejects_bad_reference_and_handles_empty_public_tests(compiler):  # noqa: F811
    row = record()
    cases = json.loads(row["reward_model"]["ground_truth"])
    cases["outputs"][0] = "oops"
    row["reward_model"]["ground_truth"] = json.dumps(cases)
    args = row["extra_info"]["tools_kwargs"]["run_codecontests_tests"]["create_kwargs"]
    public = json.loads(args["public_tests"])
    public["outputs"][0] = "oops"
    args["public_tests"] = json.dumps(public)
    filtered, report = filter_record(row, VALIDATOR)
    assert report["after"] == 1
    info = filtered["extra_info"]
    assert info["test_counts"]["public_tests"] == 0
    public = json.loads(info["tools_kwargs"]["run_codecontests_tests"]["create_kwargs"]["public_tests"])
    assert public["inputs"] == public["outputs"] == []
    assert "reference (3)" in report["removed"][0]["reason"]


def test_filter_drops_unusable_problem(compiler):  # noqa: F811
    filtered, report = filter_record(record(), VALIDATOR.replace("1, 3", "5, 6"))
    assert filtered is None and report["after"] == 0 and len(report["removed"]) == 3
    filtered, report = filter_record(record(), "not valid C++")
    assert filtered is None and report["reason"].startswith("compile:")


def test_filter_refuses_public_misalignment():
    row = record()
    row["extra_info"]["test_counts"]["public_tests"] = 0
    row["extra_info"]["test_counts"]["private_tests"] = 2
    with pytest.raises(ValueError, match="Public tests differ"):
        filter_record(row, VALIDATOR)


@pytest.mark.parametrize("multi_turn", [False, True])
def test_publish_filtered_dataset_with_audit_and_fingerprints(compiler, tmp_path, multi_turn):  # noqa: F811
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.bytedance_codecontests.filter_tests import prepare_filtered, sha256

    source, original, judges = (tmp_path / name for name in ("source", "original", "judges"))
    for directory in (source, original, judges):
        directory.mkdir()
    pq.write_table(
        pa.Table.from_pylist([dict(source="Codeforces", id="123_A", checker=CHECKER, validator=VALIDATOR)]),
        judges / "part-00000-of-00001.parquet",
    )
    for split in ("train", "valid", "test"):
        pq.write_table(pa.Table.from_pylist([problem()]), original / f"{split}-00000-of-00001.parquet")
        row = record(multi_turn=multi_turn)
        row["extra_info"]["split"] = split
        pq.write_table(pa.Table.from_pylist([row]), source / f"{split}.parquet")
    (source / "manifest.json").write_text(json.dumps(dict(input_dir=str(original), checker_dir=str(judges))))
    destination = tmp_path / "filtered"
    stale = destination.with_name("filtered.incomplete")
    stale.mkdir()
    (stale / "diagnostic.txt").write_text("previous failure")
    result = prepare_filtered(source, destination, workers=2)
    for split in ("train", "valid", "test"):
        assert result["counts"][split]["tests_before"] == 3
        assert result["counts"][split]["tests_after"] == 2
        assert result["source_sha256"][split] == sha256(source / f"{split}.parquet")
        assert result["output_sha256"][split] == sha256(destination / f"{split}.parquet")
        rows = pq.read_table(destination / f"{split}.parquet").to_pylist()
        filtered = rows[0]
        assert filtered["extra_info"]["num_tests"] == 2
        assert json.loads(filtered["reward_model"]["ground_truth"])["inputs"] == ["2", "3"]
        assert filtered["prompt"] == row["prompt"]
        assert filtered["extra_info"]["requires_checker"] is True
        if multi_turn:
            assert filtered["extra_info"]["test_counts"]["generated_tests"] == 0
        else:
            assert "test_counts" not in filtered["extra_info"]
            assert "tools_kwargs" not in filtered["extra_info"]
            assert "agent_name" not in filtered
        report = json.loads((destination / f"{split}.audit.jsonl").read_text())
        assert report["before"] == 3 and report["after"] == 2
    assert (stale / "diagnostic.txt").read_text() == "previous failure"
    assert list(tmp_path.glob("filtered.incomplete*")) == [stale]
    with pytest.raises(FileExistsError):
        prepare_filtered(source, destination)
