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
"""Public-test execution for ToolAgentLoop, using the existing node-local runner."""

import asyncio
import json
import threading
import time

from examples.codecontests.local_reward import evaluation_slot
from examples.codecontests.local_runner import iter_test_results
from examples.codecontests.time_limits import test_timeout
from verl.tools.base_tool import BaseTool
from verl.tools.schemas import ToolResponse


class CodeContestsExecutionTool(BaseTool):
    def __init__(self, config, tool_schema):
        super().__init__(config, tool_schema)
        self.instances = {}
        self.timeout = float(config.get("timeout", 5))
        self.total_timeout = float(config.get("total_timeout", 30))
        self.queue_timeout = float(config.get("queue_timeout", 60))
        self.memory_limit_mb = int(config.get("memory_limit_mb", 1024))
        self.output_limit_mb = int(config.get("output_limit_mb", 1))
        self.diagnostic_chars = int(config.get("diagnostic_chars", 512))
        self.max_code_chars = int(config.get("max_code_chars", 65536))
        if (
            min(
                self.timeout,
                self.total_timeout,
                self.queue_timeout,
                self.memory_limit_mb,
                self.output_limit_mb,
                self.diagnostic_chars,
                self.max_code_chars,
            )
            <= 0
        ):
            raise ValueError("Execution limits must be positive")

    async def create(self, instance_id=None, **kwargs):
        public = kwargs.get("create_kwargs", {}).get("public_tests")
        if isinstance(public, str):
            public = json.loads(public)
        if not isinstance(public, dict) or (
            not {"inputs", "outputs"} <= set(public)
            or set(public) - {"inputs", "outputs", "checker", "time_limit_seconds"}
        ):
            raise ValueError("Tool requires public_tests with inputs and outputs")
        if any(not isinstance(public[key], list) for key in ("inputs", "outputs")):
            raise ValueError("Public tests must be lists")
        if len(public["inputs"]) != len(public["outputs"]) or any(
            not isinstance(value, str) for key in ("inputs", "outputs") for value in public[key]
        ):
            raise ValueError("Expected aligned string public tests")
        if "checker" in public and (not isinstance(public["checker"], str) or not public["checker"].strip()):
            raise ValueError("checker must be nonempty C++ source")
        test_timeout(public, self.timeout)  # Validate before allocating an instance.
        instance_id, response = await super().create(instance_id)
        # ToolAgentLoop calls create/execute/release for EVERY call, not once per trajectory.
        self.instances[instance_id] = public
        return instance_id, response

    def _evaluate(self, code, public, cancel_event):
        queued = time.monotonic()
        with evaluation_slot(
            queue_timeout=self.queue_timeout,
            cancel_event=cancel_event,
            metadata={"scope": "tool", "total": len(public["inputs"])},
        ) as diagnostics:
            queue_seconds = time.monotonic() - queued
            started = time.monotonic()
            passed = evaluated = 0
            first_failure = None
            budget_exhausted = False
            for result in iter_test_results(
                code,
                public,
                timeout=test_timeout(public, self.timeout),
                total_timeout=self.total_timeout,
                memory_limit_mb=self.memory_limit_mb,
                output_limit_mb=self.output_limit_mb,
                diagnostic_chars=self.diagnostic_chars,
                cancel_event=cancel_event,
                progress_callback=diagnostics.update,
            ):
                evaluated += 1
                passed += int(result["passed"])
                if not result["passed"] and first_failure is None:
                    first_failure = result
                budget_exhausted |= result["status"] == "budget_exhausted"
            total = len(public["inputs"])
            complete = evaluated == total and not budget_exhausted
            feedback = {
                "scope": "public_tests",
                "status": "completed" if complete else "budget_exhausted",
                "passed": passed,
                "evaluated": evaluated,
                "total": total,
                "all_passed": complete and passed == total,
                "first_failure": first_failure,
                "note": "Only public tests were checked. Submit a complete final Python solution when ready.",
            }
            metrics = {"queue_seconds": queue_seconds, "execution_seconds": time.monotonic() - started}
            return feedback, metrics

    async def execute(self, instance_id, parameters, **kwargs):
        if not isinstance(parameters, dict) or set(parameters) != {"code"}:
            return ToolResponse(text='Invalid arguments: provide only {"code": "complete Python source"}.'), 0.0, {}
        code = parameters["code"]
        if not isinstance(code, str) or not code.strip() or len(code) > self.max_code_chars:
            return (
                ToolResponse(text=f"code must be nonempty Python source, at most {self.max_code_chars} characters."),
                0.0,
                {},
            )
        public = self.instances[instance_id]
        if not public["inputs"]:
            return (
                ToolResponse(
                    text=json.dumps(
                        {
                            "scope": "public_tests",
                            "status": "no_public_tests",
                            "total": 0,
                            "note": "No public tests are available. No passing verdict; submit your best solution.",
                        }
                    )
                ),
                0.0,
                {},
            )

        cancel_event = threading.Event()
        task = asyncio.create_task(asyncio.to_thread(self._evaluate, code, public, cancel_event))
        try:
            feedback, metrics = await asyncio.shield(task)
        except asyncio.CancelledError:
            cancel_event.set()
            # Do not release the instance while its thread still owns a slot/process.
            try:
                await asyncio.shield(task)
            except (Exception, asyncio.CancelledError):
                pass
            raise
        except Exception as error:
            # ToolAgentLoop turns tool exceptions into observations. Also mark infrastructure
            # failures so the reward function aborts instead of assigning a misleading zero.
            agent_data = kwargs.get("agent_data")
            if agent_data is not None:
                agent_data.extra_fields["codecontests_execution_error"] = True
                agent_data.extra_fields["codecontests_execution_error_detail"] = f"{type(error).__name__}: {error}"[
                    :4096
                ]
            raise
        agent_data = kwargs.get("agent_data")
        if agent_data is not None:
            fields = agent_data.extra_fields
            fields["codecontests_tool_calls"] = fields.get("codecontests_tool_calls", 0) + 1
            for key, value in metrics.items():
                key = f"codecontests_{key}"
                fields[key] = fields.get(key, 0.0) + value
        # Feedback is an observation. Only final submission correctness supplies the RL reward.
        return ToolResponse(text=json.dumps(feedback, ensure_ascii=False)), 0.0, metrics

    async def release(self, instance_id, **kwargs):
        self.instances.pop(instance_id, None)
