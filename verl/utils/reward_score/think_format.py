# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Check the thinking delimiters in the final generated assistant turn."""


def valid_think_format(tokenizer, item) -> bool:
    batch = item.batch
    prompts = batch["prompts"]
    responses = batch["responses"]
    # Streaming reward batches pad prompts/responses independently of input_ids.
    length = item.non_tensor_batch.get("response_len")
    if length is None:
        length = batch["attention_mask"][prompts.numel() :].sum().item()
    responses = responses[: int(length)]
    if not responses.numel():
        return False

    prompt_length = item.non_tensor_batch.get("prompt_len")
    if prompt_length is None:
        prompts = prompts[batch["attention_mask"][: prompts.numel()].bool()]
    else:
        prompts = prompts[: int(prompt_length)]

    context = prompts
    if "response_mask" in batch:
        # Tool results and the next assistant prefix are context for the next turn.
        context_positions = (batch["response_mask"][: len(responses)] == 0).nonzero().flatten()
        if context_positions.numel():
            start = int(context_positions[-1]) + 1
            if start == len(responses):
                return False
            context = responses[:start]
            responses = responses[start:]

    end = len(responses)
    while end and int(responses[end - 1]) in (tokenizer.eos_token_id, tokenizer.pad_token_id):
        end -= 1
    text = tokenizer.decode(responses[:end], skip_special_tokens=False).strip()
    if tokenizer.decode(context, skip_special_tokens=False).rstrip().endswith("<think>"):
        text = "<think>" + text
    if not text.startswith("<think>") or text.count("<think>") != 1 or text.count("</think>") != 1:
        return False
    reasoning, _, answer = text[len("<think>") :].partition("</think>")
    return bool(reasoning.strip() and answer.strip())
