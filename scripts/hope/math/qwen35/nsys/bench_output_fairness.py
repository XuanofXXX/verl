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
"""CPU scheduling probe for vLLM 0.29. Uses its real output loop with synthetic work."""

import asyncio
import statistics
import time
from types import SimpleNamespace

from vllm.v1.engine.async_llm import AsyncLLM

from verl.workers.rollout.vllm_rollout.output_fairness import OutputBudget


class Core:
    def __init__(self):
        self.queue = asyncio.Queue()

    async def get_output_async(self):
        return await self.queue.get()


async def run(budget_ms):
    core = Core()
    seen = []
    done = asyncio.Event()
    loop = asyncio.get_running_loop()
    control = loop.create_future()
    for i in range(3000):
        core.queue.put_nowait(SimpleNamespace(outputs=[i], timestamp=0, scheduler_stats=None))

    def process(outputs, *_):
        # Simulate 100 microseconds of synchronous CPU work per small batch.
        end = time.perf_counter() + 0.0001
        while time.perf_counter() < end:
            pass
        seen.extend(outputs)
        if len(seen) == 3000:
            done.set()
        return SimpleNamespace(request_outputs=[], reqs_to_abort=[])

    engine = SimpleNamespace(
        output_handler=None,
        engine_core=core,
        output_processor=SimpleNamespace(
            process_outputs=process, update_scheduler_stats=lambda _: None, propagate_error=control.set_exception
        ),
        log_stats=False,
        logger_manager=None,
        renderer=SimpleNamespace(mm_processor_cache=None),
    )
    AsyncLLM._run_output_handler(engine)
    if budget_ms:
        OutputBudget(core, budget_ms)
    start = loop.time()
    due = start + 0.020
    timer = loop.call_at(due, lambda: control.set_result(loop.time() - due))
    try:
        await asyncio.wait_for(done.wait(), 5)
        elapsed = loop.time() - start
        assert seen == list(range(3000))
        return 1000 * await control, 1000 * elapsed
    finally:
        timer.cancel()
        engine.output_handler.cancel()
        await asyncio.gather(engine.output_handler, return_exceptions=True)


async def main():
    for budget_ms in (0, 5):
        runs = [await run(budget_ms) for _ in range(5)]
        late, elapsed = map(statistics.median, zip(*runs, strict=True))
        print(f"{budget_ms=} control_late_ms={late:.2f} total_ms={elapsed:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
