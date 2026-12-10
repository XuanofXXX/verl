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
"""Sample the vLLM frontend even while its asyncio loop cannot run."""

import asyncio
import os
import sys
import threading
import time
import weakref
from collections import Counter


def mark(owner, event, **fields):
    detail = " ".join(f"{key}={value}" for key, value in fields.items())
    print(
        f"[weight_sync] ts={time.time():.6f} replica={getattr(owner, 'replica_rank', '?')} {event} {detail}", flush=True
    )


def _stack(thread_id):
    frame = sys._current_frames().get(thread_id)
    sites = []
    while frame is not None and len(sites) < 8:
        code = frame.f_code
        sites.append(f"{os.path.basename(code.co_filename)}:{frame.f_lineno}:{code.co_name}")
        frame = frame.f_back
    return "<".join(sites)


class FrontendTrace:
    """Read asyncio state on its owning loop. The sampler only reads snapshots."""

    def __init__(self, server):
        self.finished = self.aborted = self.route_bytes = 0
        self.last_tick = time.monotonic()
        self.lag = self.max_lag = 0.0
        self._tick(weakref.ref(server))
        threading.Thread(target=self._sample, args=(weakref.ref(server), threading.get_ident()), daemon=True).start()

    def _tick(self, ref):
        server = ref()
        if server is None:
            return
        now = time.monotonic()
        self.lag = max(0.0, now - self.last_tick - 1)
        self.max_lag = max(self.max_lag, self.lag)
        self.last_tick = now
        core = getattr(server.engine, "engine_core", None)
        queue = getattr(core, "outputs_queue", None)
        processor = getattr(server.engine, "output_processor", None)
        self.snapshot = dict(
            admitting=server._admitting,
            active=len(getattr(processor, "request_states", {})),
            queued_batches=queue.qsize() if hasattr(queue, "qsize") else -1,
        )
        budget = getattr(server, "_output_budget", None)
        if budget is not None:
            self.snapshot["output_yields_total"] = budget.yields
        asyncio.get_running_loop().call_later(1, self._tick, ref)

    def _sample(self, ref, thread_id):
        while ref() is not None:
            stacks = Counter()
            previous = start = time.monotonic()
            gap = 0.0
            while previous - start < 10:
                time.sleep(0.25)
                if ref() is None:
                    return
                stacks[_stack(thread_id)] += 1
                now = time.monotonic()
                gap = max(gap, now - previous)
                previous = now
            mark(
                ref(),
                "frontend",
                **self.snapshot,
                tick_age_s=round(previous - self.last_tick, 3),
                max_lag_s=round(self.max_lag, 3),
                sample_gap_s=round(gap, 3),
                finished_total=self.finished,
                aborted_total=self.aborted,
                route_bytes_total=self.route_bytes,
                stacks=stacks.most_common(4),
            )
