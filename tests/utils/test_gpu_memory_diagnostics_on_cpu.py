# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

import ast
import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import torch

from verl.utils import gpu_memory_diagnostics as diagnostics


def test_inventory_counts_backing_storage_once_and_does_not_retain_it():
    tensor = torch.zeros(1024)
    owner = SimpleNamespace(probs=tensor[:1], alias=tensor[2:])
    owner.cycle = owner
    ref = weakref.ref(tensor)
    report = diagnostics.storage_inventory({"dispatcher": owner}, device_type="cpu")
    assert report["storage_bytes"] == 4096  # one-element view retains the whole allocation
    assert report["storage_count"] == 1
    assert report["largest"][0]["owner"] == "dispatcher.probs"
    del tensor, owner
    gc.collect()
    assert ref() is None


def test_inventory_bounds_and_device_filter():
    tensors = [torch.ones(1) for _ in range(20)]
    report = diagnostics.storage_inventory({"many": tensors}, device_type="cpu", max_objects=5)
    assert report["truncated"]
    assert report["storage_count"] <= 4
    assert diagnostics.storage_inventory({"many": tensors})["storage_bytes"] == 0


def test_disabled_diagnostics_does_not_touch_cuda(monkeypatch):
    monkeypatch.delenv("VERL_GPU_MEMORY_DIAGNOSTICS", raising=False)

    def forbidden():
        raise AssertionError("disabled diagnostics touched CUDA")

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    diagnostics.log_gpu_memory_diagnostics("test")


def test_v1_megatron_offload_logs_model_and_optimizer_separately(monkeypatch):
    # Execute the actual V1 method with lightweight dependencies: no Megatron/GPU init.
    path = Path(__file__).resolve().parents[2] / "verl/workers/engine/megatron/transformer_impl.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "MegatronEngine")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "to")
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    cls.decorator_list = []
    cls.body = [method]
    events = []

    class Base:
        def to(self, **kwargs):
            pass

    def log(stage, **roots):
        engine = roots["engine"]
        events.append((stage, engine.module.resident, engine.optimizer.resident))

    monkeypatch.setattr(diagnostics, "log_gpu_memory_diagnostics", log)
    namespace = {
        "Base": Base,
        "get_device_name": lambda: "cuda",
        "offload_megatron_model_to_cpu": lambda model: setattr(model, "resident", False),
        "offload_megatron_optimizer": lambda opt: setattr(opt, "resident", False),
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), str(path), "exec"), namespace)
    engine = namespace["MegatronEngine"]()
    engine.module = SimpleNamespace(resident=True)
    engine.optimizer = SimpleNamespace(resident=True)
    engine.to("cpu")
    assert events == [
        ("megatron/before_offload", True, True),
        ("megatron/after_model_offload", False, True),
        ("megatron/after_offload", False, False),
    ]


def test_report_separates_process_memory_and_limits_logging(monkeypatch, caplog):
    import json

    monkeypatch.setenv("VERL_GPU_MEMORY_DIAGNOSTICS", "1")
    monkeypatch.setenv("VERL_GPU_MEMORY_DIAGNOSTICS_LIMIT", "1")
    monkeypatch.setattr(diagnostics, "_counts", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda device: {})
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 200)
    monkeypatch.setattr(diagnostics, "_process_memory", lambda device: 500)
    monkeypatch.setattr(diagnostics.gc, "get_objects", lambda: [])
    diagnostics.log_gpu_memory_diagnostics("test")
    diagnostics.log_gpu_memory_diagnostics("test")
    records = [r for r in caplog.records if "[gpu-memory-diagnostics]" in r.message]
    assert len(records) == 1
    report = json.loads(records[0].message.split("] ", 1)[1])
    assert report["allocated_bytes"] == 100
    assert report["reserved_bytes"] == 200
    assert report["process_bytes"] == 500
    assert report["process_minus_reserved_bytes"] == 300
