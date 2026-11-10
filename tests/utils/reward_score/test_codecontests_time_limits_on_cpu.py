"""Check original duration conversion and the actual tool/reward execution paths."""

import asyncio
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from examples.codecontests.add_time_limits import restore
from examples.codecontests.multiturn_reward import compute_score
from examples.codecontests.prepare_data import convert_problem
from examples.codecontests.time_limits import raw_time_limit_seconds
from tests.utils.reward_score.test_codecontests_multiturn_on_cpu import make_tool
from tests.utils.reward_score.test_codecontests_on_cpu import problem


@pytest.mark.parametrize(
    "raw,expected", [(None, None), ({"seconds": 0, "nanos": 0}, None), ({"seconds": 1, "nanos": 500000000}, 1.5)]
)
def test_duration(raw, expected):
    assert raw_time_limit_seconds(raw) == expected


def test_restore_preserves_filtered_tests(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    original = problem()
    original["time_limit"] = {"seconds": 0, "nanos": 150000000}
    pq.write_table(pa.Table.from_pylist([original]), raw / "train-00000-of-00001.parquet")
    row = convert_problem(original, "train", 0, multi_turn=True)
    assert json.loads(row["reward_model"]["ground_truth"])["time_limit_seconds"] == 0.15
    source = tmp_path / "source"
    source.mkdir()
    # Simulate an older filtered dataset, retaining only a subset of hidden tests.
    truth = json.loads(row["reward_model"]["ground_truth"])
    truth.pop("time_limit_seconds")
    truth["inputs"], truth["outputs"] = truth["inputs"][:2], truth["outputs"][:2]
    row["reward_model"]["ground_truth"] = json.dumps(truth)
    pq.write_table(pa.Table.from_pylist([row]), source / "train.parquet")
    dest = tmp_path / "restored"
    restore(source, raw, dest, splits=("train",))
    updated = pq.read_table(dest / "train.parquet").to_pylist()[0]
    result = json.loads(updated["reward_model"]["ground_truth"])
    assert result.pop("time_limit_seconds") == 0.15
    assert result == truth
    public = json.loads(
        updated["extra_info"]["tools_kwargs"]["run_codecontests_tests"]["create_kwargs"]["public_tests"]
    )
    assert public["time_limit_seconds"] == 0.15
    assert updated["prompt"] == row["prompt"]
    with pytest.raises(FileExistsError):
        restore(source, raw, dest, splits=("train",))


def test_per_problem_limit_reaches_tool_and_multiturn_reward():
    # This program would finish under both old defaults (5s and 10s).
    code = "import time; time.sleep(0.8); print(1)"
    cases = {"inputs": [""], "outputs": ["1"], "time_limit_seconds": 0.15}

    async def execute():
        tool = make_tool()
        instance, _ = await tool.create(create_kwargs={"public_tests": cases})
        try:
            response, _, _ = await tool.execute(instance, {"code": code})
            feedback = json.loads(response.text)
            assert feedback["first_failure"]["status"] == "timeout"
        finally:
            await tool.release(instance)

    asyncio.run(execute())
    result = compute_score("codecontests", "", cases, extra_info={"last_assistant_response": f"```python\n{code}\n```"})
    assert result["timeouts"] == 1 and result["score"] == 0


@pytest.mark.parametrize("limit", [-1, 0, float("nan"), float("inf")])
def test_invalid_prepared_limit_rejected(limit):
    async def execute():
        tool = make_tool()
        with pytest.raises(ValueError, match="time_limit_seconds"):
            await tool.create(
                create_kwargs={"public_tests": {"inputs": [""], "outputs": ["1"], "time_limit_seconds": limit}}
            )
        assert not tool.instances

    asyncio.run(execute())
