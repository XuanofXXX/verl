# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""R3 routed_experts alignment regression tests.

This is the small, fast (CPU-only, no Megatron/vLLM/Ray) test for the
"last-token" misalignment that broke R3 router replay.

Background (see r3_token_misalignment_report.md):
  vLLM's `enable_return_routed_experts` captures expert routing only for
  positions that were *forwarded as input*. The final sampled token is
  never forwarded (generation stops), so its routing is not captured:
      routed_experts.seq_len == prompt_len + response_len - 1
  while actor input_ids has length prompt_len + response_len.

  verl uses next-token shift (logits[t] predicts token[t+1]); the last
  position's logits never enter the loss (sliced off by [:, -R-1:-1]).
  So the last token's routing is *unneeded* — but the packed routed_experts
  must still align 1:1 with input_ids per sample, otherwise per-sample
  boundaries shift by 1 and the replay routes token i's experts onto token
  j (pearson 0.34, ppl 32x).

  Fix (agent_loop.py + agent_loop_tq.py): when routed_experts is one token
  shorter than input_ids, append an all--1 sentinel row at the END so lengths
  match. Actor replay routes sentinel rows natively and excludes them from
  rollout-vs-actor drift metrics.

These tests mirror the inline production fix (agent_loop.py + agent_loop_tq.py),
kept in sync with those two sites. Run with:
    .venv/bin/python -m pytest tests/workers/test_r3_routed_experts_alignment.py
"""

import torch


def vllm_capture_lengths(prompt_len: int, response_len: int) -> int:
    """How many routing rows vLLM captures for one request.

    vLLM forwards each token once as input (prefill + decode steps) to
    produce the *next* token; the final sampled token is never forwarded,
    so its routing is not captured.
    """
    return prompt_len + response_len - 1


def backfill_last_token(rte: torch.Tensor, valid_len: int) -> torch.Tensor:
    """Local mirror of the inline R3 fix in agent_loop.py / agent_loop_tq.py.

    The production code inlines this (one row shorter -> append an all--1
    sentinel at the END so routed_experts aligns 1:1 with input_ids). Keep in
    sync.
    """
    if rte.shape[0] == valid_len - 1:
        fill = torch.full((1, *rte.shape[1:]), -1, dtype=torch.int64, device=rte.device)
        return torch.cat([rte.to(torch.int64), fill], dim=0)
    return rte


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_vllm_captures_one_fewer_than_input_ids():
    """vLLM routed_experts is one token shorter than actor input_ids."""
    for prompt_len, resp_len in [(5, 10), (1, 1), (50, 30), (2048, 4096)]:
        rte_len = vllm_capture_lengths(prompt_len, resp_len)
        input_len = prompt_len + resp_len
        assert rte_len == input_len - 1, (prompt_len, resp_len, rte_len, input_len)
    print("[ok] vLLM captures prompt+response-1 (last token missing)")


def test_backfill_aligns_single_sample():
    """Back-fill one sentinel row so routed_experts == input_ids length."""
    prompt_len, resp_len, layers, topk = 5, 8, 4, 2
    rte_len = vllm_capture_lengths(prompt_len, resp_len)  # 12
    rte = torch.randint(0, 128, (rte_len, layers, topk), dtype=torch.int64)
    out = backfill_last_token(rte, valid_len=prompt_len + resp_len)
    assert out.shape[0] == prompt_len + resp_len  # 13
    assert out.shape[1:] == (layers, topk)
    # Only the last row is the sentinel fill; everything else is unchanged.
    assert torch.equal(out[:-1], rte)
    assert (out[-1] == -1).all()
    print("[ok] back-fill pads one sentinel row at the END, preserving real routing")


def test_backfill_idempotent_when_already_aligned():
    """If routed_experts already matches input_ids (gap=0), do nothing."""
    rte = torch.randint(0, 128, (13, 4, 2), dtype=torch.int64)
    out = backfill_last_token(rte, valid_len=13)
    assert out.shape[0] == 13
    assert torch.equal(out, rte)
    print("[ok] no-op when routed_experts already aligned")


def test_per_sample_alignment_after_packing():
    """The actual bug: packed multi-sample misalignment is fixed by back-fill.

    Before the fix, routed_experts is 1 row shorter per sample, so when two
    samples are concatenated the second sample's routing shifts by 1 onto
    sample 1's last token. After back-fill, per-sample boundaries align.
    """
    layers, topk = 3, 2
    # Two samples, each prompt+response = 4, routed_experts = 3 (vLLM).
    s1 = torch.full((3, layers, topk), 1, dtype=torch.int64)  # all expert 1
    s2 = torch.full((3, layers, topk), 2, dtype=torch.int64)  # all expert 2
    valid_len = 4  # prompt+response per sample

    # --- BEFORE fix: concat raw (length 3 each) -> sample 2 shifts onto s1 ---
    raw = torch.cat([s1, s2], dim=0)  # [6, layers, topk]
    # token index 3 (first of "sample 2") already carries expert 2, but it
    # should still be sample 1's territory (sample 1 has 4 valid positions).
    assert raw[3, 0, 0].item() == 2, "sanity: raw concat has s2 at index 3"

    # --- AFTER fix: back-fill each sample, then concat (length 4 each) ---
    f1 = backfill_last_token(s1, valid_len)
    f2 = backfill_last_token(s2, valid_len)
    fixed = torch.cat([f1, f2], dim=0)  # [8, layers, topk]
    assert fixed.shape[0] == 8
    # Sample 1 occupies [0:4], all expert 1 (the last row is the sentinel).
    assert (fixed[:3] == 1).all()
    assert (fixed[3] == -1).all()  # sentinel row at end of sample 1
    # Sample 2 occupies [4:8], all expert 2.
    assert (fixed[4:7] == 2).all()
    assert (fixed[7] == -1).all()
    # The crucial property: sample 2's real routing starts at index 4, not 3.
    assert fixed[4, 0, 0].item() == 2 and fixed[3, 0, 0].item() == -1
    print("[ok] back-fill keeps per-sample boundaries aligned (no shift)")


def test_last_position_logits_excluded_from_loss():
    """Why native fallback for the sentinel does not affect policy loss.

    verl computes log_probs as logits[t] -> token[t+1], then slices
    [:, -response_length-1 : -1]. So the last position's logits (the one
    we back-filled with a sentinel routing row) never contribute to the loss.
    """
    prompt_len, resp_len = 5, 8
    total = prompt_len + resp_len  # 13 positions of logits
    # The slice used by verl (log_probs_from_logits_response):
    used = total - resp_len - 1  # start = -(resp_len+1) = -9 -> indices [4..11]
    end = total - 1  # -1 -> index 11 (excludes index 12, the last position)
    used_positions = list(range(used, end))  # [4,5,6,7,8,9,10,11] = resp_len=8
    assert len(used_positions) == resp_len
    assert used_positions[-1] == total - 2  # last used logits position
    assert total - 1 not in used_positions  # the very last position is NOT used
    print("[ok] next-token shift slices off the last logits position (sentinel is safe)")


def test_gather_does_not_misalign_after_backfill():
    """scores.gather(1, top_indices) must index the same token on both sides."""
    torch.manual_seed(0)
    n_tokens, topk = 13, 2
    # Replayed routing (from vLLM + back-fill): [n_tokens, topk] for one layer.
    top_indices = torch.randint(0, 128, (n_tokens, topk), dtype=torch.int64)
    scores = torch.randn(n_tokens, 128)
    probs = scores.gather(1, top_indices)
    # gather must take scores[i] for top_indices[i] — same row, no shift.
    for i in range(n_tokens):
        for j in range(topk):
            assert probs[i, j].item() == scores[i, top_indices[i, j]].item()
