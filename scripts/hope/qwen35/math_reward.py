# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Binary DAPO-Math and AIME scoring for Qwen3.5. The reward loop applies the format penalty."""

from verl.utils.reward_score import default_compute_score


def compute_score(data_source, solution_str, ground_truth, extra_info=None, *, require_think_close=False, **kwargs):
    # The prompt can supply the opening tag. Split before the DAPO scorer truncates its input.
    _, closed, answer = solution_str.rpartition("</think>")
    if (require_think_close and not closed) or "<think>" in answer or not answer.strip():
        # Keep DAPO's prediction field and AIME's scalar return type even when skipping the verifier.
        if data_source in ("math_dapo", "math", "math_dapo_reasoning"):
            return {"score": 0.0, "acc": False, "pred": "[INVALID]"}
        return 0.0

    result = default_compute_score(data_source, answer, ground_truth, extra_info, **kwargs)
    if isinstance(result, dict):
        result["score"] = float(result["acc"])
    return result
