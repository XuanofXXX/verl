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

from examples.codecontests.prepare_data import convert_problem
from examples.codecontests.reward import compute_score, evaluate, extract_code


def problem():
    return {
        "name": "test",
        "description": "public statement",
        "input_file": "",
        "output_file": "",
        "public_tests": {"input": ["public"], "output": ["a"]},
        "private_tests": {"input": ["secret"], "output": ["b"]},
        "generated_tests": {"input": ["generated"], "output": ["c"]},
        "solutions": {"solution": ["reference code"]},
    }


def test_conversion_keeps_tests_and_solutions_out_of_prompt():
    record = convert_problem(problem(), "train", 0)
    assert record["data_source"] == "codecontests"
    prompt = str(record["prompt"])
    assert "secret" not in prompt and "reference code" not in prompt
    assert json.loads(record["reward_model"]["ground_truth"])["inputs"] == ["public", "secret", "generated"]


def test_file_io_tasks_are_skipped():
    item = problem()
    item["input_file"] = "input.txt"
    assert convert_problem(item, "train", 0) is None


def test_mismatched_tests_fail():
    item = problem()
    item["private_tests"]["output"] = []
    with pytest.raises(ValueError, match="Mismatched"):
        convert_problem(item, "train", 0)


@pytest.mark.parametrize("results,score", [([True] * 11, 1), ([True] * 10 + [False], 0), ([-3] * 11, 0)])
def test_binary_score_checks_beyond_first_ten(monkeypatch, results, score):
    from verl.utils.reward_score.sandbox_fusion import utils

    monkeypatch.setattr(utils, "check_correctness", lambda **kwargs: (results, []))
    result = evaluate("print(1)", {"inputs": [""] * 11, "outputs": ["1"] * 11}, sandbox_url="http://test/run_code")
    assert result["score"] == score
    assert result["total"] == 11


def test_api_failure_is_not_wrong_answer(monkeypatch):
    from verl.utils.reward_score.sandbox_fusion import utils

    monkeypatch.setattr(utils, "check_correctness", lambda **kwargs: ([-1], []))
    with pytest.raises(RuntimeError, match="Sandbox API"):
        evaluate("print(1)", {"inputs": [""], "outputs": ["1"]}, sandbox_url="http://test/run_code")


def test_training_requires_sandbox(monkeypatch):
    monkeypatch.delenv("CODECONTESTS_SANDBOX_URL", raising=False)
    with pytest.raises(ValueError, match="CODECONTESTS_SANDBOX_URL"):
        compute_score("codecontests", "```python\nprint(1)\n```", "{}")


def test_extract_fenced_python():
    assert extract_code("reasoning\n```python\nprint(1)\n```") == "print(1)"
    assert extract_code("not code") is None


def test_local_parquet_conversion_stops_before_next_download(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.codecontests.prepare_data import convert_shards

    raw = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist([problem(), problem()]), raw)

    def shards():
        yield raw
        raise AssertionError("Limit should prevent fetching the next shard")

    output = tmp_path / "train.parquet"
    assert convert_shards(shards(), output, "train", limit=1) == 1
    records = pq.read_table(output).to_pylist()
    assert len(records) == 1
    assert json.loads(records[0]["reward_model"]["ground_truth"])["inputs"] == ["public", "secret", "generated"]


def test_failed_conversion_preserves_previous_output(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.codecontests.prepare_data import convert_shards

    raw = tmp_path / "raw.parquet"
    pq.write_table(pa.Table.from_pylist([problem()]), raw)
    output = tmp_path / "train.parquet"
    output.write_bytes(b"previous output")

    def shards():
        yield raw
        raise RuntimeError("download failed")

    with pytest.raises(RuntimeError, match="download failed"):
        convert_shards(shards(), output, "train")
    assert output.read_bytes() == b"previous output"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["raw.parquet", "train.parquet"]


@pytest.mark.parametrize(
    "code,expected,score",
    [
        ("print(input())", "hello\n", 1),
        ("print('wrong')", "hello\n", 0),
        ("raise RuntimeError('bad')", "hello\n", 0),
        ("print('1  2')", "1\n2\n", 1),
    ],
)
def test_local_subprocess_scoring(code, expected, score):
    result = evaluate(code, {"inputs": ["hello\n"], "outputs": [expected]}, backend="local", timeout=3)
    assert result["score"] == score


def test_local_timeout():
    result = evaluate("while True: pass", {"inputs": [""], "outputs": [""]}, backend="local", timeout=0.2)
    assert result["score"] == 0
    assert result["timeouts"] == 1


def test_local_tests_have_fresh_directories():
    code = "from pathlib import Path\np=Path('state')\nprint(p.exists())\np.write_text('changed')"
    result = evaluate(code, {"inputs": ["", ""], "outputs": ["False", "False"]}, backend="local")
    assert result["passed"] == 2


def test_local_output_limit():
    from examples.codecontests.local_runner import check_correctness

    passed, statuses = check_correctness(
        "print('x' * (2 * 1024 * 1024))",
        {"inputs": [""], "outputs": [""]},
        output_limit_mb=1,
    )
    assert passed == [False]
    assert statuses == ["runtime_error"]


def test_local_memory_limit():
    result = evaluate(
        "x = bytearray(256 * 1024 * 1024)",
        {"inputs": [""], "outputs": [""]},
        backend="local",
        memory_limit_mb=64,
    )
    assert result["score"] == 0
    assert result["runtime_errors"] == 1


@pytest.mark.parametrize("nested", [True, False])
def test_discover_complete_local_shards(tmp_path, nested):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.codecontests.prepare_data import local_shards, prepare

    directory = tmp_path / "data" if nested else tmp_path
    directory.mkdir(exist_ok=True)
    for index in [1, 0]:
        pq.write_table(pa.Table.from_pylist([problem()]), directory / f"train-{index:05d}-of-00002-abc.parquet")
    files = local_shards(tmp_path, "train")
    assert files[0].name.startswith("train-00000")
    prepare(tmp_path / "output", ["train"], 1, tmp_path)
    assert pq.read_table(tmp_path / "output/train.parquet").num_rows == 1


def test_incomplete_local_download_is_rejected(tmp_path):
    from examples.codecontests.prepare_data import local_shards

    (tmp_path / "train-00000-of-00002-abc.parquet").touch()
    with pytest.raises(ValueError, match="expected 2"):
        local_shards(tmp_path, "train")


def test_unfinished_parquet_is_rejected(tmp_path):
    from examples.codecontests.prepare_data import local_shards

    (tmp_path / "train-00000-of-00001-abc.parquet").write_bytes(b"unfinished download")
    with pytest.raises(ValueError, match="Unreadable Parquet"):
        local_shards(tmp_path, "train")


def test_missing_split_does_not_replace_existing_output(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from examples.codecontests.prepare_data import prepare

    pq.write_table(pa.Table.from_pylist([problem()]), tmp_path / "train-00000-of-00001-abc.parquet")
    output = tmp_path / "output"
    output.mkdir()
    (output / "train.parquet").write_bytes(b"previous output")
    with pytest.raises(ValueError, match="No valid shards"):
        prepare(output, ["train", "valid"], 0, tmp_path)
    assert (output / "train.parquet").read_bytes() == b"previous output"
