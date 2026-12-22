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
"""Local-only CodeContests scoring, with no remote execution backend."""

import json
import re

from examples.codecontests.local_runner import check_correctness


def final_answer(completion: str, *, require_think_close: bool) -> str:
    """Qwen can open <think> in the prompt, outside the generated text."""
    _, closed, answer = completion.rpartition("</think>")
    if (require_think_close and not closed) or "<think>" in answer:
        return ""
    return answer


def extract_code(completion):
    blocks = re.findall(r"```python\s*\n(.*?)```", completion, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else None


def evaluate(code, cases, *, timeout=10, memory_limit_mb=1024, stop_on_failure=False, progress_callback=None):
    if isinstance(cases, str):
        cases = json.loads(cases)
    if not cases.get("inputs") or len(cases["inputs"]) != len(cases.get("outputs", [])):
        raise ValueError("Expected nonempty, aligned inputs and outputs")
    local_cases = {"inputs": list(cases["inputs"]), "outputs": list(cases["outputs"])}
    if "checker" in cases:
        local_cases["checker"] = cases["checker"]
    failures = []
    results, statuses = check_correctness(
        code,
        local_cases,
        timeout=timeout,
        memory_limit_mb=memory_limit_mb,
        stop_on_failure=stop_on_failure,
        failure_details=failures,
        progress_callback=progress_callback,
    )
    passed = sum(result is True for result in results)
    total = len(local_cases["inputs"])
    score = float(len(results) == total and passed == total)
    return {
        "score": score,
        "acc": score,
        "passed": passed,
        "total": total,
        "timeouts": statuses.count("timeout"),
        "runtime_errors": statuses.count("runtime_error"),
        "evaluated": len(results),
        "failure_reason": failures[0]["status"] if failures else "",
        "first_failure": json.dumps(failures[0], ensure_ascii=False) if failures else "null",
    }
