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
"""Cooperative scheduling for the vLLM V1 output consumer."""

import asyncio
import time
import weakref


class OutputBudget:
    """Give ready control tasks a turn between complete EngineCore output batches.

    AsyncLLM looks up get_output_async on the client each iteration. A nonempty
    asyncio.Queue can satisfy that await indefinitely without suspending. Wrap
    only this client, leaving vLLM's chunk processing and FIFO ordering intact.
    """

    def __init__(self, core, budget_ms: int):
        if budget_ms <= 0:
            raise ValueError("output budget must be positive when enabled")
        self.interval = budget_ms / 1000
        self.deadline = time.monotonic() + self.interval
        self.yields = 0
        # Do not keep the client alive through its own callback.
        self._read = weakref.WeakMethod(core.get_output_async)
        core.get_output_async = self.get_output_async

    async def get_output_async(self):
        if time.monotonic() >= self.deadline:
            # Yield before dequeue so cancellation here cannot lose an output.
            await asyncio.sleep(0)
            self.yields += 1
            self.deadline = time.monotonic() + self.interval
        return await self._read()()
