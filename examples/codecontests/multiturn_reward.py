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
"""Score only the last assistant submission, never a tool result or previous attempt."""

import re

from examples.codecontests.local_reward import compute_score as score_submission
from examples.codecontests.local_scoring import final_answer


def compute_score(data_source, solution_str, ground_truth, extra_info=None, *, require_think_close=False, **kwargs):
    extra_info = extra_info or {}
    if data_source == "livecodebench_v6" and "last_assistant_response" not in extra_info:
        from examples.codecontests.livecodebench_reward import compute_score as score_validation

        return score_validation(
            data_source, solution_str, ground_truth, extra_info, require_think_close=require_think_close, **kwargs
        )

    if "last_assistant_response" not in extra_info:
        raise ValueError(
            "Multi-turn scoring requires last_assistant_response from examples/codecontests/agent_loop.yaml"
        )
    if extra_info.get("codecontests_execution_error"):
        detail = extra_info.get("codecontests_execution_error_detail", "original error unavailable")
        raise RuntimeError(f"CodeContests execution infrastructure failed; refusing a misleading reward: {detail}")
    submission = extra_info["last_assistant_response"]
    # This example uses the Hermes/Qwen tool format. A final tool call is not a final answer,
    # including when max_assistant_turns prevents it from being executed.
    if extra_info.get("last_assistant_response_truncated") or "<tool_call>" in submission:
        submission = ""
    submission = final_answer(submission, require_think_close=require_think_close)
    # If the last block is incomplete, do not fall back to an earlier complete block.
    starts = list(re.finditer(r"```python\s*\n", submission, flags=re.IGNORECASE))
    submission = submission[starts[-1].start() :] if starts else ""
    if data_source == "livecodebench_v6":
        from examples.codecontests.livecodebench_reward import compute_score as score_validation

        # The final turn has already passed the thinking delimiter check above.
        result = score_validation(data_source, submission, ground_truth, extra_info, **kwargs)
    else:
        result = score_submission(data_source, submission, ground_truth, extra_info=extra_info, **kwargs)
    for key in ("tool_calls", "queue_seconds", "execution_seconds"):
        result[f"tool_{key}" if key != "tool_calls" else key] = extra_info.get(f"codecontests_{key}", 0)
    return result
