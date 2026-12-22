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

"""Sufficient statistics for pre-DAPO metrics. Merge counts before computing ratios."""

from collections import Counter

RAW_ROLLOUT_COUNTS = "_raw_rollout_counts"


def group_counts(scores, accuracy=None) -> Counter:
    """Summarize one complete prompt. Use unshaped accuracy when supplied."""
    outcomes = scores if accuracy is None else accuracy
    return Counter(
        groups=1,
        rows=len(scores),
        score=sum(scores),
        correct=int(all(x == 1 for x in outcomes)),
        incorrect=int(all(x == 0 for x in outcomes)),
        **{f"n/{len(scores)}": 1, f"passed/{len(scores)}": int(any(x == 1 for x in outcomes))},
    )


def raw_rollout_metrics(counts: Counter) -> dict[str, float]:
    """Count failed groups only in the availability denominator, never as zero rewards."""
    groups = counts["groups"]
    if not groups:
        return {"rollout_raw/valid_group_ratio": 0.0} if counts["failed"] else {}
    metrics = {
        "rollout_raw/prompt_count": groups,
        "rollout_raw/score/mean": counts["score"] / counts["rows"],
        "rollout_raw/prompt_all_correct_ratio": counts["correct"] / groups,
        "rollout_raw/prompt_all_incorrect_ratio": counts["incorrect"] / groups,
        "rollout_raw/prompt_mixed_ratio": (groups - counts["correct"] - counts["incorrect"]) / groups,
        "rollout_raw/valid_group_ratio": groups / (groups + counts["failed"]),
    }
    for key, total in counts.items():
        if key.startswith("n/"):
            n = key[2:]
            metrics[f"rollout_raw/pass@{n}"] = counts[f"passed/{n}"] / total
    return metrics
