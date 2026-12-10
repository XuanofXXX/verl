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
"""Checker-backed rewards, data isolation, and judge infrastructure errors."""

import json
import shutil

import pytest

from examples.bytedance_codecontests.checker import DEFAULT_TESTLIB, compile_checker
from examples.bytedance_codecontests.prepare_data import convert_problem, load_checkers, prepare, problem_key
from examples.codecontests.local_reward import compute_score
from examples.codecontests.local_runner import iter_test_results
from examples.codecontests.local_scoring import evaluate

CHECKER = r"""
#include "testlib.h"
#include <set>
int main(int argc, char **argv) {
    registerTestlibCmd(argc, argv);
    int n = inf.readLong(1, 1000000, "n");
    std::set<int> jury, output;
    for (int i=0; i<n; ++i) jury.insert(ans.readInt());
    for (int i=0; i<n; ++i) output.insert(ouf.readInt());
    if (jury == output) quitf(_ok, "same set");
    quitf(_wa, "different set");
}
"""


@pytest.fixture
def compiler(monkeypatch, tmp_path):
    if not DEFAULT_TESTLIB.exists() or not shutil.which("g++"):
        pytest.skip("Install g++ and run python -m examples.bytedance_codecontests.setup_testlib")
    monkeypatch.setenv("CODECONTESTS_TESTLIB", str(DEFAULT_TESTLIB))
    monkeypatch.setenv("CODECONTESTS_CHECKER_CACHE", str(tmp_path / "cache"))
    return compile_checker(CHECKER)


def problem():
    return {
        "source": 2,
        "name": "123_A. Sets",
        "cf_contest_id": 123,
        "cf_index": "A",
        "description": "Print the set.",
        "time_limit": None,
        "input_file": "",
        "output_file": "",
        "public_tests": {"input": ["2"], "output": ["1 2"]},
        "private_tests": {"input": ["3"], "output": ["100 101 102"]},
        "generated_tests": {"input": ["4"], "output": ["200 201 202 203"]},
        "solutions": {"solution": ["SECRET_REFERENCE"]},
    }


def test_alternative_valid_output_and_wrong_answer(compiler):
    cases = {"inputs": ["2"], "outputs": ["1 2"], "checker": CHECKER}
    assert evaluate("print('2 1')", cases)["score"] == 1
    assert evaluate("print('2 3')", cases)["score"] == 0
    assert evaluate("print('2 1 extra')", cases)["score"] == 0
    assert evaluate("print('2 1')", {"inputs": ["2"], "outputs": ["1 2"]})["score"] == 0
    assert compile_checker(CHECKER) == compiler
    reward = compute_score(
        "codecontests", "```python\nprint('2 1')\n```", json.dumps(cases), extra_info={"requires_checker": True}
    )
    assert reward["score"] == 1


def test_checker_runtime_excludes_training_environment(monkeypatch, tmp_path):
    from examples.bytedance_codecontests.checker import judge_output

    monkeypatch.setenv("LD_LIBRARY_PATH", "/unused/training-libs")
    monkeypatch.setenv("TRAINING_ONLY", "present")
    binary = tmp_path / "check-env"
    binary.write_text(
        '#!/bin/sh\ntest -z "${LD_LIBRARY_PATH+x}" && test -z "${TRAINING_ONLY+x}" && test "$OMP_NUM_THREADS" = 1\n'
    )
    binary.chmod(0o755)
    assert judge_output(binary, tmp_path)[:2] == (True, "ok")


def test_bad_reference_is_infrastructure_error(compiler):
    with pytest.raises(RuntimeError, match="Checker failed \\(3\\)"):
        evaluate("print('1 2')", {"inputs": ["2"], "outputs": ["oops"], "checker": CHECKER})


def test_mixed_readlong_bounds_preserve_64bit_ranges(compiler):
    source = r"""
#include "testlib.h"
int main(int argc, char **argv) {
    registerTestlibCmd(argc, argv);
    long long maximum = 1000000000000000000LL;
    inf.readLong(0, maximum, "mixed_upper");
    inf.readLong(-maximum, 0, "mixed_lower");
    inf.readLong(0, 1000000000000000000LL);
    inf.readLong(-1000000000000000000LL, 0);
    inf.readLong(0, 10, "int_bounds");
    inf.readLong(0ULL, 18446744073709551615ULL, "unsigned_bounds");
    if (ouf.readLong(0, maximum) == ans.readLong(0, maximum)) quitf(_ok, "equal");
    quitf(_wa, "different");
}
"""
    cases = {
        "inputs": [
            "1000000000000000000 -1000000000000000000 999999999999999999 -999999999999999999 10 18446744073709551615"
        ],
        "outputs": ["1000000000000000000"],
        "checker": source,
    }
    assert evaluate("print(10**18)", cases)["score"] == 1
    assert evaluate("print(10**18 + 1)", cases)["score"] == 0
    assert evaluate("print(-1)", cases)["score"] == 0


def test_reference_audit_detects_incompatible_tests(compiler):
    from examples.bytedance_codecontests.audit_checkers import audit_record

    row = convert_problem(problem(), "test", 17, {("Codeforces", "123_A"): CHECKER}, multi_turn=True)
    before = json.dumps(row)
    result = audit_record(row)
    assert result["status"] == "reference_checks_passed" and result["checked_cases"] == 3
    assert json.dumps(row) == before
    cases = json.loads(row["reward_model"]["ground_truth"])
    cases["inputs"][1] = "0"
    row["reward_model"]["ground_truth"] = json.dumps(cases)
    result = audit_record(row)
    assert result["status"] == "failed" and result["case_index"] == 1
    assert result["checked_cases"] == 1 and "(stdin)" in result["error"]
    assert audit_record(row, compile_only=True)["status"] == "compiled"
    cases["checker"] = "invalid C++"
    row["reward_model"]["ground_truth"] = json.dumps(cases)
    result = audit_record(row)
    assert result["status"] == "failed" and "compilation failed" in result["error"]


def test_compile_error_is_not_wrong_answer(compiler):
    with pytest.raises(RuntimeError, match="compilation failed"):
        compile_checker("this is not C++")


def test_no_silent_fallback():
    with pytest.raises(ValueError, match="requires a checker"):
        compute_score(
            "codecontests",
            "```python\nprint(1)\n```",
            {"inputs": [""], "outputs": ["1"]},
            extra_info={"requires_checker": True},
        )


def test_preserves_original_problem_and_public_hidden_test_boundary():
    from examples.codecontests.prepare_data import convert_problem as original_convert

    original = original_convert(problem(), "test", 17, multi_turn=True)
    row = convert_problem(problem(), "test", 17, {("Codeforces", "123_A"): CHECKER}, multi_turn=True)
    assert row["data_source"] == "codecontests"
    assert row["prompt"] == original["prompt"]
    assert "SECRET_REFERENCE" not in str(row)
    assert row["extra_info"]["split"] == "test" and row["extra_info"]["index"] == 17
    public = json.loads(row["extra_info"]["tools_kwargs"]["run_codecontests_tests"]["create_kwargs"]["public_tests"])
    assert public == {"inputs": ["2"], "outputs": ["1 2"], "checker": CHECKER, "time_limit_seconds": None}
    truth = json.loads(row["reward_model"]["ground_truth"])
    assert truth.pop("checker") == CHECKER
    assert truth == json.loads(original["reward_model"]["ground_truth"])
    assert row["extra_info"]["requires_checker"]


@pytest.mark.parametrize(
    "source,name,key",
    [
        (1, "brcktsrm", ("CodeChef", "brcktsrm")),
        (5, "p00001 Some contest", ("AtCoder", "p00001")),
        (6, "p00001 Another contest", ("AIZU", "p00001")),
    ],
)
def test_identity_includes_platform(source, name, key):
    assert problem_key({"source": source, "name": name}) == key


def test_missing_checker_is_excluded():
    assert convert_problem(problem(), "train", 0, {}) is None
    assert convert_problem(problem(), "train", 0, {("AtCoder", "123_A"): CHECKER}) is None


def test_only_top_level_checkers_and_original_splits_are_used(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    checkers = tmp_path / "checkers"
    checkers.mkdir()
    shard = checkers / "part-00000-of-00001.parquet"
    pq.write_table(pa.Table.from_pylist([{"source": "Codeforces", "id": "123_A", "checker": CHECKER}]), shard)
    nested = checkers / "ignored_variant"
    nested.mkdir()
    (nested / "part-00000-of-00020.parquet").write_bytes(b"not even parquet")
    assert load_checkers(checkers) == {("Codeforces", "123_A"): CHECKER}
    source = tmp_path / "original"
    source.mkdir()
    unmatched = problem()
    unmatched["cf_index"] = "B"
    pq.write_table(pa.Table.from_pylist([problem(), unmatched]), source / "valid-00000-of-00001.parquet")
    output = tmp_path / "converted"
    counts = prepare(source, checkers, output, splits=["valid"], multi_turn=True)
    assert counts["valid"]["written"] == 1 and counts["valid"]["missing_checker"] == 1
    rows = pq.read_table(output / "valid.parquet").to_pylist()
    assert rows[0]["extra_info"]["split"] == "valid"
    assert not (output / "train.parquet").exists()
    with pytest.raises(FileExistsError):
        prepare(source, checkers, output, splits=["valid"])
    shard.rename(checkers / "part-00000-of-00002.parquet")
    with pytest.raises(ValueError, match="Incomplete"):
        load_checkers(checkers)


def test_checker_budget_exhaustion(compiler, monkeypatch):
    from examples.bytedance_codecontests import checker

    def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(checker, "_run", timeout)
    results = list(
        iter_test_results("print('1 2')", {"inputs": ["2"], "outputs": ["1 2"], "checker": CHECKER}, total_timeout=2)
    )
    assert results[0]["status"] == "budget_exhausted"
    assert not results[0]["passed"]


@pytest.mark.asyncio
async def test_tool_uses_checker_and_reports_feedback(compiler):
    from tests.utils.reward_score.test_codecontests_multiturn_on_cpu import make_tool

    tool = make_tool()
    instance, _ = await tool.create(
        create_kwargs={
            "public_tests": {
                "inputs": ["2"],
                "outputs": ["1 2"],
                "checker": CHECKER,
            }
        }
    )
    try:
        response, _, _ = await tool.execute(instance, {"code": "print('2 1')"})
        assert json.loads(response.text)["all_passed"]
        response, _, _ = await tool.execute(instance, {"code": "print('3 1')"})
        failure = json.loads(response.text)["first_failure"]
        assert failure["status"] == "wrong_answer"
        assert "different set" in failure["checker_message"]
    finally:
        await tool.release(instance)


def test_loader_failure_is_not_a_judge_verdict(monkeypatch, tmp_path):
    from examples.bytedance_codecontests import checker

    monkeypatch.setattr(checker, "_run", lambda *args, **kwargs: (1, "shared library missing"))
    with pytest.raises(RuntimeError, match="Checker failed"):
        checker.judge_output(tmp_path / "checker", tmp_path)


def test_checker_timeout_is_not_wrong_answer(monkeypatch, tmp_path):
    from examples.bytedance_codecontests import checker

    def timeout(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(checker, "_run", timeout)
    with pytest.raises(RuntimeError, match="Checker timed out"):
        checker.judge_output(tmp_path / "checker", tmp_path)
