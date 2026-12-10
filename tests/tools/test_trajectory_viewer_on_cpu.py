# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for decoded rollout conversations in the local viewer."""

import json

import pytest

from tools.trajectory_viewer import server


@pytest.fixture
def ling_row():
    return {
        "input": (
            "SYSTEMYou are solving a household task in ALFWorld.\ndetailed thinking off"
            "HUMANYour task is to: put a book in sofa.\nAvailable actions:\ngo to dresser 1"
            "ASSISTANT\n<think></think>"
        ),
        "output": (
            "go to dresser 1HUMANYou arrive at dresser 1. On the dresser 1, you see a book 2."
            "\nAvailable actions:\ntake book 2 from dresser 1"
            "ASSISTANT\n<think></think>take book 2 from dresser 1"
            "HUMANYou pick up the book 2.\nAvailable actions:\ngo to sofa 1"
            "ASSISTANT\n<think></think>go to sofa 1"
        ),
        "score": 0.0,
        "step": 71,
        "steps": 3,
    }


def test_ling_headers_split_actions_and_observations(ling_row):
    prompt = server.parse_messages(ling_row["input"], "user")
    assert [message["role"] for message in prompt] == ["system", "user"]
    assert prompt[1]["content"].startswith("Your task is to: put a book in sofa.")

    messages = server.parse_messages(ling_row["output"], "assistant")
    assert [message["role"] for message in messages] == ["assistant", "user", "assistant", "user", "assistant"]
    assert [message["content"] for message in messages if message["role"] == "assistant"] == [
        "go to dresser 1",
        "take book 2 from dresser 1",
        "go to sofa 1",
    ]
    # Count actual responses, independently of ALFWorld's recorded environment steps.
    assert server.count_turns({"output": ling_row["output"]}) == 3


def test_ling_index_and_render_use_the_same_message_boundaries(ling_row, tmp_path):
    path = tmp_path / "71.jsonl"
    path.write_text(json.dumps(ling_row) + "\n", encoding="utf-8")
    _, (rows, _) = server.index_file(str(path))
    assert rows[0]["num_turn"] == 3
    assert rows[0]["preview"].startswith("Your task is to:")
    row = server.read_row(str(path), 0)
    assert row == ling_row
    rendered = server.render_row(row)
    assert rendered.count('class="message role-system"') == 1
    assert rendered.count('class="message role-user"') == 3
    assert rendered.count('class="message role-assistant"') == 3
    assert "&lt;think&gt;&lt;/think&gt;" not in rendered


def test_unclosed_ling_tool_call_cannot_swallow_following_turns():
    output = (
        "bad SYSTEM text<tool_call>invalid payload"
        "HUMANInvalid action. Choose exactly one available command."
        "ASSISTANT\n<think></think>look"
    )
    assert server.parse_messages(output, "assistant") == [
        {"role": "assistant", "content": "bad SYSTEM text"},
        {"role": "tool_call", "content": "invalid payload", "unclosed": True},
        {"role": "user", "content": "Invalid action. Choose exactly one available command."},
        {"role": "assistant", "content": "look"},
    ]
    assert server.count_turns({"output": output}) == 2


def test_ling_preserves_nonempty_thinking_and_literal_role_names():
    messages = server.parse_messages(
        "lookHUMANThe label says:\nassistant\nSYSTEM STATUS"
        "ASSISTANT\n<think>Read the label first.</think>examine label",
        "assistant",
    )
    assert messages[1] == {"role": "user", "content": "The label says:\nassistant\nSYSTEM STATUS"}
    assert messages[2] == {"role": "assistant", "content": "<think>Read the label first.</think>examine label"}


@pytest.mark.parametrize("empty_turn", [0, 1, 2])
def test_empty_ling_actions_remain_visible_and_count_as_turns(empty_turn):
    actions = ["look", "inventory", "help"]
    actions[empty_turn] = ""
    output = "HUMANObservationASSISTANT\n<think></think>".join(actions)
    messages = server.parse_messages(output, "assistant")
    assert [message["content"] for message in messages if message["role"] == "assistant"] == actions
    assert server.count_turns({"output": output}) == 3
    assert "空回复" in server.render_row({"output": output})


@pytest.mark.parametrize(
    "text",
    [
        "Explain SYSTEM, HUMAN and ASSISTANT roles.",
        "The HUMAN asks the ASSISTANT\nfor help.",
        "```text\nSYSTEMexampleHUMANquestionASSISTANT\n<think></think>answer\n```",
        "~~~text\nSYSTEMexampleHUMANquestionASSISTANT\n<think></think>answer\n~~~",
    ],
)
def test_plain_text_and_fenced_examples_are_not_ling_conversations(text):
    assert server.parse_messages(text, "user") == [{"role": "user", "content": text}]


def test_qwen_roles_and_tool_calls_still_parse():
    prompt = 'system\nUse <tool_call>{"name": "run"}</tool_call>.\nuser\nRun the tests.\nassistant\n'
    messages = server.parse_messages(prompt, "user")
    assert [message["role"] for message in messages] == ["system", "user"]
    assert "<tool_call>" in messages[0]["content"]
    output = (
        'Running.\n<tool_call>{"name": "run", "arguments": {}}</tool_call>\n'
        'tool\n<tool_response>{"passed": 1}</tool_response>\nassistant\nDone.'
    )
    messages = server.parse_messages(output, "assistant")
    assert [message["role"] for message in messages] == ["assistant", "tool_call", "tool_response", "assistant"]
    assert messages[1]["content"] == {"name": "run", "arguments": {}}
    assert not messages[1]["unclosed"]
    assert server.count_turns({"output": output}) == 2


def test_structured_message_roles_are_authoritative():
    output = [
        {"role": "assistant", "content": "These are role names:\nuser\nassistant"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "run", "arguments": "{}"}}]},
    ]
    assert server.parse_messages(output, "assistant") == [
        {"role": "assistant", "content": "These are role names:\nuser\nassistant"},
        {"role": "tool_call", "content": {"name": "run", "arguments": "{}"}},
    ]
    assert server.count_turns({"output": output}) == 2


@pytest.mark.parametrize("key", ["num_turn", "num_turns", "__num_turns__"])
def test_recorded_turn_count_still_takes_precedence(key, ling_row):
    assert server.count_turns({**ling_row, key: 7}) == 7
