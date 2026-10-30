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
"""GPU utilization monitoring via NVML.

A background daemon thread polls each visible GPU's utilization / memory /
power at a fixed interval. ``lap()`` returns the average over all samples
collected since the previous call and resets the accumulators, so calling it
once per training iteration yields the per-iter average utilization
(multiple samples taken *within* the iter, then averaged).

Modeled on Megatron's ``EnergyMonitor`` (poll-at-iter-boundary + lap), but
for instantaneous utilization rather than monotonically-increasing energy
counters, so sampling is done by a background thread instead of two
endpoint reads.

NOTE: This monitors the *physical GPUs visible to the process that hosts the
monitor*. In verl's Ray PPO setup the ``fit`` loop runs in the TaskRunner
driver process, which is co-located on a GPU node. NVML reads physical
devices regardless of CUDA context, so on a single-node run this covers all
training GPUs; on a multi-node run it covers only the driver node's GPUs
(the driver node also participates in training, so the numbers are still
meaningful, just not cluster-wide). No cross-rank all-reduce is performed.
"""

import logging
import threading

logger = logging.getLogger(__name__)

try:
    from pynvml import (
        NVMLError,
        nvmlDeviceGetCount,
        nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetMemoryInfo,
        nvmlDeviceGetPowerUsage,
        nvmlDeviceGetUtilizationRates,
        nvmlInit,
        nvmlShutdown,
    )

    _has_nvml = True
except ImportError:
    _has_nvml = False


class GpuUtilMonitor:
    """Sample GPU utilization in a background thread and average per ``lap()``.

    Usage::

        mon = GpuUtilMonitor(interval=0.5)
        mon.setup()
        mon.start()
        for step in steps:
            ... train ...
            metrics.update(mon.lap())   # avg util over this iter
        mon.shutdown()
    """

    def __init__(self, interval: float = 0.5) -> None:
        self._interval = interval
        self._handles = []
        self._n_devices = 0
        self._thread = None
        self._stop_event = threading.Event()
        # Per-device running accumulators (populated by the sampler thread).
        # util/memory are 0-100 percentages; power is in watts.
        self._util_sum = []
        self._mem_sum = []
        self._power_sum = []
        self._count = 0
        self._lock = threading.Lock()
        self._enabled = False

    def setup(self) -> None:
        """Initialize NVML and grab handles for all visible GPUs."""
        if not _has_nvml:
            logger.warning("pynvml not available; GpuUtilMonitor is disabled.")
            return
        try:
            nvmlInit()
            self._n_devices = nvmlDeviceGetCount()
            self._handles = [nvmlDeviceGetHandleByIndex(i) for i in range(self._n_devices)]
            self._util_sum = [0.0] * self._n_devices
            self._mem_sum = [0.0] * self._n_devices
            self._power_sum = [0.0] * self._n_devices
            self._enabled = self._n_devices > 0
            if not self._enabled:
                logger.warning("NVML reports 0 GPUs; GpuUtilMonitor is disabled.")
        except NVMLError as e:
            logger.warning("NVML init failed (%s); GpuUtilMonitor is disabled.", e)
            self._enabled = False

    def start(self) -> None:
        """Start the background sampler thread (idempotent)."""
        if not self._enabled or self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._sample_loop, name="gpu-util-monitor", daemon=True)
        self._thread.start()

    def _sample_loop(self) -> None:
        while not self._stop_event.wait(self._interval):
            with self._lock:
                for i, handle in enumerate(self._handles):
                    try:
                        util = nvmlDeviceGetUtilizationRates(handle)
                        mem = nvmlDeviceGetMemoryInfo(handle)
                        power = nvmlDeviceGetPowerUsage(handle)  # mW
                        self._util_sum[i] += float(util.gpu)
                        self._mem_sum[i] += 100.0 * mem.used / mem.total if mem.total > 0 else 0.0
                        self._power_sum[i] += power / 1000.0  # -> W
                    except NVMLError:
                        # Skip this sample for this device; count not incremented
                        # so the averages stay consistent.
                        continue
                self._count += 1

    def lap(self) -> dict:
        """Return average GPU metrics since the last ``lap()`` and reset.

        Returns an empty dict if monitoring is disabled or no samples were
        collected (e.g. the iter was shorter than the sampling interval).
        """
        if not self._enabled:
            return {}
        with self._lock:
            if self._count == 0:
                return {}
            count = self._count
            util_avg = [s / count for s in self._util_sum]
            mem_avg = [s / count for s in self._mem_sum]
            power_avg = [s / count for s in self._power_sum]
            # Reset accumulators for the next lap.
            self._util_sum = [0.0] * self._n_devices
            self._mem_sum = [0.0] * self._n_devices
            self._power_sum = [0.0] * self._n_devices
            self._count = 0

        def _stats(vals):
            return min(vals), sum(vals) / len(vals), max(vals)

        u_min, u_mean, u_max = _stats(util_avg)
        m_min, m_mean, m_max = _stats(mem_avg)
        p_min, p_mean, p_max = _stats(power_avg)
        return {
            "gpu/util/mean": u_mean,
            "gpu/util/min": u_min,
            "gpu/util/max": u_max,
            "gpu/mem_used_pct/mean": m_mean,
            "gpu/mem_used_pct/min": m_min,
            "gpu/mem_used_pct/max": m_max,
            "gpu/power_w/mean": p_mean,
            "gpu/power_w/min": p_min,
            "gpu/power_w/max": p_max,
            "gpu/util/collect_samples": float(count),
            "gpu/util/collect_devices": float(self._n_devices),
        }

    def shutdown(self) -> None:
        """Stop the sampler thread and shut down NVML."""
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=self._interval + 1.0)
            self._thread = None
        if self._enabled and _has_nvml:
            try:
                nvmlShutdown()
            except NVMLError:
                pass
        self._enabled = False
