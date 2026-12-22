# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from verl.experimental.agent_loop import AgentLoopOutput
from verl.experimental.reward_loop.reward_loop import RewardLoopWorker
from verl.trainer.ppo.reward import load_reward_manager
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
from verl.utils.reward_score.think_format import valid_think_format


class TextTokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(int(token)) for token in ids if not skip_special_tokens or int(token) > 1)


async def _score_v1(
    monkeypatch, prompt, prior, generated, penalty, *, source="math_dapo", custom=None, correct_only=False
):
    config = OmegaConf.create(
        {
            "reward": {
                "reward_kwargs": {"think_format_penalty": penalty, "think_format_correct_only": correct_only},
                "reward_model": {"enable": False},
                "reward_manager": {"source": "register", "name": "naive"},
                "custom_reward_function": custom or {"path": None},
            }
        }
    )
    tokenizer = TextTokenizer()

    def init_manager(worker):
        worker.input_tokenizer = tokenizer
        worker.reward_manager = load_reward_manager(config, tokenizer)

    monkeypatch.setattr(RewardLoopWorker, "_init_reward_fn", init_manager)
    reward_worker = RewardLoopWorker(config)
    cls = AgentLoopWorkerTQ.__ray_metadata__.modified_class
    worker = cls.__new__(cls)
    worker.config = config
    worker.reward_loop_worker_handles = [
        SimpleNamespace(compute_score=SimpleNamespace(remote=reward_worker.compute_score))
    ]
    worker._compute_multi_modal_inputs = lambda *args: None
    worker._get_mm_processor_kwargs = lambda *args: {}
    worker._compute_position_ids = lambda ids, *args: torch.zeros_like(ids)
    previous_turn = "work</think> call tool" if prior else ""
    output = AgentLoopOutput(
        prompt_ids=list(map(ord, prompt)),
        response_ids=[*map(ord, previous_turn + prior + generated), tokenizer.eos_token_id],
        response_mask=[1] * len(previous_turn) + [0] * len(prior) + [1] * (len(generated) + 1),
        metrics={},
    )
    await worker._compute_score([output], {"data_source": source, "reward_model": {"ground_truth": "42"}})
    return output.reward_score, output.extra_fields["reward_extra_info"]


@pytest.mark.parametrize(
    ("prompt", "prior", "generated", "valid"),
    [
        ("assistant\n<think>\n", "", "work</think> Answer: 42", True),
        ("assistant\n", "", "<think>work</think> Answer: 42", True),
        ("assistant\n", "", "work</think> Answer: 42", False),
        ("assistant\n<think>", "", "draft Answer: 42", False),
        ("assistant\n<think>", "", "<think>work</think> Answer: 42", False),
        ("assistant\n<think>", "", "work</think></think> Answer: 42", False),
        ("assistant\n<think>", "", "work</think>  ", False),
        ("assistant\n<think>", "", "</think> Answer: 42", False),
        ("assistant\n<think>", "tool says </think>\nassistant\n<think>\n", "draft Answer: 42", False),
        ("assistant\n<think>", "tool says </think>\nassistant\n<think>\n", "work</think> Answer: 42", True),
    ],
)
def test_v1_think_format_reward(monkeypatch, prompt, prior, generated, valid):
    original, raw = asyncio.run(_score_v1(monkeypatch, prompt, prior, generated, 0))
    shaped, info = asyncio.run(_score_v1(monkeypatch, prompt, prior, generated, 1))
    assert "think_format_valid" not in raw
    assert info["acc"] == raw["acc"]
    assert info["think_format_valid"] == int(valid)
    assert info["think_format_reward"] == (0 if valid else -1)
    assert shaped == original + info["think_format_reward"]


def test_colocated_reward_uses_valid_tokens_and_final_assistant_turn():
    # V1 colocated RM right-pads prompts and responses independently.
    prompt = list(map(ord, "assistant\n<think>\n"))
    first = list(map(ord, "first</think> tool call"))
    tool = list(map(ord, "result </think>\nassistant\n<think>\n"))
    final = list(map(ord, "proof</think> 42")) + [TextTokenizer.eos_token_id]
    tokens = first + tool + final
    batch = {
        "prompts": torch.tensor(prompt + [0, 0]),
        "responses": torch.tensor(tokens + [0, 0]),
        "attention_mask": torch.tensor([1] * len(prompt) + [0, 0] + [1] * len(tokens) + [0, 0]),
        "response_mask": torch.tensor([1] * len(first) + [0] * len(tool) + [1] * len(final) + [0, 0]),
    }
    item = SimpleNamespace(batch=batch, non_tensor_batch={})
    assert valid_think_format(TextTokenizer(), item)
    # A trajectory ending in tool context has no final generated turn.
    batch["attention_mask"][-(len(final) + 2) :] = 0
    assert not valid_think_format(TextTokenizer(), item)


@pytest.mark.parametrize("correct_only", [False, True])
@pytest.mark.parametrize("source", ["math_dapo", "Maxwell-Jia/AIME_2024", "yentinglin/aime_2025", "aime2026"])
@pytest.mark.parametrize(
    ("generated", "correct", "valid"),
    [
        (r"work</think> \boxed{42}", True, True),
        (r"draft \boxed{42}</think> \boxed{13}", False, True),
        (r"draft \boxed{42}</think> no answer", False, True),
        (r"draft \boxed{42}", False, False),
        (r"draft \boxed{42}</think>   ", False, False),
        (r"work</think><think>draft \boxed{42}", False, False),
        (r"</think> \boxed{42}", True, False),
        (r"work</think>draft</think> \boxed{42}", True, False),
        ("work</think>" + " " * 400 + r"\boxed{42}", True, True),
    ],
)
def test_qwen35_math_v1_reward(monkeypatch, source, generated, correct, valid, correct_only):
    def verify(answer, ground_truth):
        assert answer.strip() and "draft" not in answer and "</think>" not in answer
        return float(answer.strip() == rf"\boxed{{{ground_truth}}}")

    monkeypatch.setattr("verl.utils.reward_score.math_verify.compute_score", verify)
    custom = {
        "path": str(Path(__file__).resolve().parents[4] / "scripts/hope/qwen35/math_reward.py"),
        "name": "compute_score",
        "reward_kwargs": {"require_think_close": True},
    }
    penalty = 0.1 if correct_only else 1.0
    score, info = asyncio.run(
        _score_v1(
            monkeypatch,
            "assistant\n<think>",
            "",
            generated,
            penalty,
            source=source,
            custom=custom,
            correct_only=correct_only,
        )
    )
    assert info["acc"] == correct
    assert info["think_format_valid"] == valid
    assert info["think_format_reward"] == (0 if valid or (correct_only and not correct) else -penalty)
    assert score == float(correct) + info["think_format_reward"]
