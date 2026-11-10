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
"""Binary reward helpers and the optional remote Sandbox Fusion training entry."""

import json
import os
import re
import threading

_SANDBOX_SEMAPHORE = threading.BoundedSemaphore(8)


def extract_code(completion):
    blocks = re.findall(r"```python\s*\n(.*?)```", completion, flags=re.DOTALL | re.IGNORECASE)
    return blocks[-1].strip() if blocks else None


def evaluate(
    code, cases, *, backend="sandbox", sandbox_url=None, timeout=10, memory_limit_mb=1024, stop_on_failure=False
):
    if isinstance(cases, str):
        cases = json.loads(cases)
    if not cases.get("inputs") or len(cases["inputs"]) != len(cases.get("outputs", [])):
        raise ValueError("Expected nonempty, aligned inputs and outputs")
    # Some execution harnesses mutate test objects.
    original_cases = cases
    cases = {"inputs": list(cases["inputs"]), "outputs": list(cases["outputs"])}
    if "checker" in original_cases:
        cases["checker"] = original_cases["checker"]
        if backend != "local":
            raise ValueError("Custom checkers require the local backend")
    if backend == "local":
        from examples.codecontests.local_runner import check_correctness

        failure_details = []
        results, statuses = check_correctness(
            code,
            cases,
            timeout=timeout,
            memory_limit_mb=memory_limit_mb,
            stop_on_failure=stop_on_failure,
            failure_details=failure_details,
        )
    elif backend == "sandbox":
        from verl.utils.reward_score.sandbox_fusion.utils import check_correctness

        if not sandbox_url:
            raise ValueError("Set CODECONTESTS_SANDBOX_URL to a Sandbox Fusion /run_code endpoint")
        results, _ = check_correctness(
            sandbox_fusion_url=sandbox_url,
            in_outs=cases,
            generation=code,
            timeout=timeout,
            concurrent_semaphore=_SANDBOX_SEMAPHORE,
            memory_limit_mb=memory_limit_mb,
        )
    else:
        raise ValueError(f"Unknown backend: {backend}")
    if backend == "sandbox" and (len(results) != len(cases["inputs"]) or any(r == -1 for r in results)):
        raise RuntimeError("Sandbox API failed or returned incomplete results; refusing a misleading zero reward")
    passed = sum(result is True for result in results)
    total = len(cases["inputs"])
    success = len(results) == total and passed == total
    result = {"score": float(success), "acc": float(success), "passed": passed, "total": total}
    if backend == "local":
        result.update(
            {
                "timeouts": statuses.count("timeout"),
                "runtime_errors": statuses.count("runtime_error"),
                "evaluated": len(results),
                # JSON text remains compatible with reward metric aggregation.
                "failure_reason": failure_details[0]["status"] if failure_details else "",
                "first_failure": json.dumps(failure_details[0], ensure_ascii=False) if failure_details else "null",
            }
        )
    return result


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    if data_source != "codecontests":
        raise ValueError(f"Unexpected data source: {data_source}")
    url = os.environ.get("CODECONTESTS_SANDBOX_URL")
    if not url:
        raise ValueError("CODECONTESTS_SANDBOX_URL is required; training does not execute generated code locally")
    code = extract_code(solution_str)
    if code is None:
        return {"score": 0.0, "acc": 0.0, "passed": 0, "total": len(json.loads(ground_truth)["inputs"])}
    return evaluate(code, ground_truth, sandbox_url=url)
