# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Keep the actual sampling distributions through the V1 asynchronous client."""

from unittest.mock import AsyncMock

import pytest
from omegaconf import OmegaConf

from verl.workers.rollout import llm_server
from verl.workers.rollout.llm_server import FullyAsyncLLMServerClient
from verl.workers.rollout.replica import TokenOutput


def client(k=2):
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "name": "vllm",
                    "response_length": 8,
                    "score_centering_topk": k,
                }
            }
        }
    )
    return FullyAsyncLLMServerClient(config=config, load_balancer_handle=None)


def segment(tokens, step, stop="completed"):
    return TokenOutput(
        token_ids=tokens,
        log_probs=[-0.5] * len(tokens),
        stop_reason=stop,
        extra_fields={
            "sc_topk_ids": [[token, token + 100] for token in tokens],
            "sc_topk_logprobs": [[-0.1 * step, -2.0] for _ in tokens],
            "global_steps": step,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [False, True])
async def test_preserves_sampler_distribution_on_completion_and_resume(monkeypatch, resume):
    outputs = [segment([1, 2], 1)]
    if resume:
        outputs[0].stop_reason = "aborted"
        outputs += [TokenOutput(token_ids=[], stop_reason="aborted"), segment([3], 2)]
    generate = AsyncMock(side_effect=outputs)
    monkeypatch.setattr(llm_server.LLMServerClient, "generate", generate)
    monkeypatch.setattr(llm_server.asyncio, "sleep", AsyncMock())
    result = await client().generate("request", prompt_ids=[10, 11], sampling_params={"max_tokens": 8})
    expected_tokens = [1, 2, 3] if resume else [1, 2]
    assert result.token_ids == expected_tokens
    assert result.extra_fields["sc_topk_ids"] == [[token, token + 100] for token in expected_tokens]
    expected_logps = [[-0.1, -2.0], [-0.1, -2.0]] + ([[-0.2, -2.0]] if resume else [])
    assert result.extra_fields["sc_topk_logprobs"] == expected_logps
    if resume:
        assert generate.call_args.kwargs["prompt_ids"] == [10, 11, 1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_rows", [None, [], [[1, 2], [3, 4]]])
async def test_rejects_missing_or_misaligned_segment_at_client(monkeypatch, bad_rows):
    output = segment([1], 1)
    if bad_rows is None:
        del output.extra_fields["sc_topk_ids"]
    else:
        output.extra_fields["sc_topk_ids"] = bad_rows
    monkeypatch.setattr(llm_server.LLMServerClient, "generate", AsyncMock(return_value=output))
    with pytest.raises(RuntimeError, match="sc_topk_ids"):
        await client().generate("request", prompt_ids=[10], sampling_params={})


@pytest.mark.asyncio
async def test_disabled_does_not_require_sampler_distributions(monkeypatch):
    output = TokenOutput(token_ids=[1], log_probs=[-0.5], stop_reason="completed")
    monkeypatch.setattr(llm_server.LLMServerClient, "generate", AsyncMock(return_value=output))
    result = await client(k=0).generate("request", prompt_ids=[10], sampling_params={})
    assert result.token_ids == [1]
    assert "sc_topk_ids" not in result.extra_fields
