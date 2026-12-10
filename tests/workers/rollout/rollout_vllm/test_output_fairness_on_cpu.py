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
import asyncio
import gc
import weakref

import pytest

pytest.importorskip("vllm")

from verl.workers.rollout.vllm_rollout.output_fairness import OutputBudget


class Core:
    def __init__(self):
        self.queue = asyncio.Queue()

    async def get_output_async(self):
        return await self.queue.get()


def test_control_runs_between_batches_without_reordering():
    async def run():
        core = Core()
        budget = OutputBudget(core, 5000)
        items = [object() for _ in range(3)]
        for item in items:
            core.queue.put_nowait(item)
        events = []
        asyncio.get_running_loop().call_soon(events.append, "pause")
        events.append(await core.get_output_async())
        assert budget.yields == 0
        budget.deadline = 0
        events.append(await core.get_output_async())
        events.append(await core.get_output_async())
        assert events == [items[0], "pause", *items[1:]]
        assert budget.yields == 1

    asyncio.run(run())


def test_cancellation_at_yield_preserves_next_output():
    async def run():
        core = Core()
        budget = OutputBudget(core, 5)
        core.queue.put_nowait("final")
        budget.deadline = 0
        reader = asyncio.create_task(core.get_output_async())
        asyncio.get_running_loop().call_soon(reader.cancel)
        with pytest.raises(asyncio.CancelledError):
            await reader
        assert core.queue.get_nowait() == "final"

    asyncio.run(run())


def test_budget_is_instance_local_and_does_not_retain_client():
    core = Core()
    other = Core()
    budget = OutputBudget(core, 5)
    assert other.get_output_async.__self__ is other
    ref = weakref.ref(core)
    del core
    gc.collect()
    assert ref() is None
    assert budget.yields == 0
