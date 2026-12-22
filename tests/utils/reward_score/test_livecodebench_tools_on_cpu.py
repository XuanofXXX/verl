# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.codecontests.livecodebench_tools import LiveCodeBenchToolDataset, public_examples
from examples.codecontests.multiturn_dataset import CodeContestsMultiturnDataset
from examples.codecontests.multiturn_reward import compute_score
from verl.tools.tool_registry import initialize_tools_from_config

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    "statement,source",
    [
        ("Sample Input 1\n\n2\r\n3\n\nSample Output 1\n\n5\n\n", "print(int(input()) + int(input()))"),
        (
            'Input: words = ["a","b"], i = 1\nOutput: "b"\n'
            "Implement the method word in class Solution and return the result.",
            "class Solution:\n    def word(self, words: List[str], i: int): return words[i]",
        ),
    ],
)
def test_offers_only_visible_examples(monkeypatch, statement, source):
    original = {
        "data_source": "livecodebench_v6",
        "raw_prompt": [{"role": "user", "content": statement}],
        "reward_model": {"ground_truth": "private-value"},
    }
    monkeypatch.setattr(CodeContestsMultiturnDataset, "__getitem__", lambda self, item: original)
    row = object.__new__(LiveCodeBenchToolDataset)[0]
    assert row["agent_name"] == "codecontests_tool_agent"
    assert "private-value" not in json.dumps([row["raw_prompt"], row["tools_kwargs"]])
    tool = initialize_tools_from_config(ROOT / "examples/codecontests/livecodebench_tools.yaml")[0]

    async def run():
        uid, _ = await tool.create(**row["tools_kwargs"]["run_codecontests_tests"])
        state = SimpleNamespace(extra_fields={})
        observation, reward, _ = await tool.execute(uid, {"code": source}, agent_data=state)
        await tool.release(uid)
        assert json.loads(observation.text)["all_passed"]
        assert reward == 0 and state.extra_fields["codecontests_tool_calls"] == 1

    asyncio.run(run())


def test_no_fallback_to_private_cases():
    with pytest.raises(ValueError):
        public_examples("No examples")


def test_lcb_judges_only_final_submission(monkeypatch):
    seen = []

    def judge(path, source, cases):
        seen.append(source)
        return True

    monkeypatch.setattr("examples.codecontests.livecodebench_reward._run_judge", judge)
    draft = "thinking</think>\n```python\nprint(0)\n```"
    final = "thinking</think>\n```python\nprint(1)\n```"
    for text, expected in [("<tool_call>", 0), (final, 1)]:
        result = compute_score(
            "livecodebench_v6",
            draft,
            {"inputs": ["1"], "outputs": ["1"]},
            {"last_assistant_response": text, "codecontests_tool_calls": 1},
            require_think_close=True,
            livecodebench_judge="unused",
        )
        assert result["acc"] == expected and result["tool_calls"] == 1
    assert seen == ["print(1)"]
