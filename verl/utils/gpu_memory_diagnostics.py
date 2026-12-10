# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
"""Opt-in, read-only CUDA ownership diagnostics at V1 offload boundaries.

Set VERL_GPU_MEMORY_DIAGNOSTICS=1 in Ray's runtime_env.env_vars. Each stage
is logged twice per process by default (override VERL_GPU_MEMORY_DIAGNOSTICS_LIMIT).
No tensor contents are logged, caches cleared, or garbage collection forced.
"""

import gc
import json
import logging
import os
import sys
import types
from collections import deque

import torch

logger = logging.getLogger(__name__)
_counts = {}


def storage_inventory(roots, device_type="cuda", max_objects=100000):
    """Count backing storage once, including views; never retain tensor objects.

    Paths are examples of owners, not exhaustive referrer lists. Ordinary object
    attributes and containers are inspected without invoking properties. Traversal
    is bounded; C++-only references and autograd saved tensors may be absent.
    """
    queue = deque((name, value, 0) for name, value in roots.items())
    seen = set()
    truncated = False
    storages = {}
    while queue and len(seen) < max_objects:
        path, obj, depth = queue.popleft()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            try:
                if obj.device.type != device_type:
                    continue
                storage = obj.untyped_storage()
                size = storage.nbytes()
                if not size:
                    continue
                key = (str(obj.device), storage.data_ptr())
                if key not in storages:
                    storages[key] = {
                        "owner": path,
                        "storage_bytes": size,
                        "shape": list(obj.shape),
                        "dtype": str(obj.dtype),
                    }
            except (RuntimeError, NotImplementedError):
                # Nested / wrapper tensors may not expose ordinary storage.
                continue
        elif depth < 16:
            if isinstance(obj, dict):
                children = ((str(k) if isinstance(k, (str, int)) else type(k).__name__, v) for k, v in obj.items())
            elif isinstance(obj, (list, tuple)):
                children = ((str(i), v) for i, v in enumerate(obj))
            elif not isinstance(obj, (type, types.ModuleType, types.FunctionType, types.MethodType)):
                children = vars(obj).items() if hasattr(obj, "__dict__") else ()
            else:
                children = ()
            for key, value in children:
                if len(queue) + len(seen) >= max_objects:
                    truncated = True
                    break
                queue.append((f"{path}.{key}", value, depth + 1))
    rows = sorted(storages.values(), key=lambda row: row["storage_bytes"], reverse=True)
    return {
        "storage_bytes": sum(row["storage_bytes"] for row in rows),
        "storage_count": len(rows),
        "truncated": truncated or bool(queue),
        "largest": rows[:30],
    }


def _process_memory(device):
    """Use UUID, not local CUDA ordinal, to resolve a CUDA_VISIBLE_DEVICES remap."""
    import pynvml

    pynvml.nvmlInit()
    try:
        uuid = torch.cuda.get_device_properties(device).uuid
        handle = pynvml.nvmlDeviceGetHandleByUUID(str(uuid))
        for process in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
            if process.pid == os.getpid():
                value = process.usedGpuMemory
                if value is not None and value != pynvml.NVML_VALUE_NOT_AVAILABLE:
                    return int(value)
        return None
    finally:
        pynvml.nvmlShutdown()


def log_gpu_memory_diagnostics(stage, **roots):
    """Log current-process allocator totals and representative tensor owners."""
    if os.getenv("VERL_GPU_MEMORY_DIAGNOSTICS") != "1":
        return
    try:
        limit = int(os.getenv("VERL_GPU_MEMORY_DIAGNOSTICS_LIMIT", "2"))
        if _counts.get(stage, 0) >= limit or not torch.cuda.is_available():
            return
        _counts[stage] = _counts.get(stage, 0) + 1
        device = torch.cuda.current_device()
        torch.cuda.synchronize(device)
        stats = torch.cuda.memory_stats(device)
        report = {
            "stage": stage,
            "pid": os.getpid(),
            "rank": os.getenv("RANK"),
            "device": device,
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "active_bytes": stats.get("active_bytes.all.current"),
            "inactive_split_bytes": stats.get("inactive_split_bytes.all.current"),
        }
        try:
            report["process_bytes"] = _process_memory(device)
            if report["process_bytes"] is not None:
                report["process_minus_reserved_bytes"] = report["process_bytes"] - report["reserved_bytes"]
        except Exception as exc:
            report["process_memory_unavailable"] = type(exc).__name__
        # Include known Python globals without importing optional GPU packages.
        for name in (
            "megatron.core.parallel_state",
            "megatron.core.transformer.moe.fused_a2a",
            "transformer_engine.pytorch.module.base",
            "verl.utils.megatron.router_replay_patch",
        ):
            module = sys.modules.get(name)
            if module is not None:
                roots[name] = vars(module)
        replay = sys.modules.get("verl.utils.megatron.router_replay_patch")
        if replay is not None and hasattr(replay, "RouterReplay"):
            roots["RouterReplay.router_instances"] = replay.RouterReplay.router_instances
        report["known_owners"] = storage_inventory(roots)
        # A separate census finds Python-visible tensors held outside the engine.
        # Release the temporary references immediately; don't force gc or empty_cache.
        objects = gc.get_objects()
        tensors = {f"gc_tensor_{i}": obj for i, obj in enumerate(objects) if issubclass(type(obj), torch.Tensor)}
        del objects
        report["python_tensor_census"] = storage_inventory(tensors)
        del tensors
        logger.warning("[gpu-memory-diagnostics] %s", json.dumps(report, sort_keys=True))
    except Exception:
        # Diagnostic failures must never interrupt training or mask its exception.
        logger.warning("[gpu-memory-diagnostics] failed at %s", stage, exc_info=True)
