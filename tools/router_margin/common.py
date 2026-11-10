# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Capture identities and bounded, response-only router snapshots."""

import hashlib
import json
from pathlib import Path


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def checkpoint_identity(model):
    """Fingerprint config/index and shard metadata; NOT a full weight checksum."""
    model = Path(model).resolve()
    files = sorted(model.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors checkpoint at {model}")
    metadata = {
        "path": str(model),
        "config": json.loads((model / "config.json").read_text()),
        "shards": [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in files],
    }
    index = model / "model.safetensors.index.json"
    if index.exists():
        metadata["index"] = json.loads(index.read_text())
    return digest(metadata)


def tensor_digest(tensor):
    # Normalize dtype so BF16 weights and their exact FP32 expansion compare equal.
    return hashlib.sha256(tensor.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def check_router_weights(model, layer, weight, bias):
    import torch
    from safetensors import safe_open

    model = Path(model)
    index = model / "model.safetensors.index.json"
    mapping = json.loads(index.read_text())["weight_map"] if index.exists() else None
    hashes = {}
    for suffix, actual in [("weight", weight), ("expert_bias", bias)]:
        key = f"model.layers.{layer}.mlp.gate.{suffix}"
        filename = mapping[key] if mapping else "model.safetensors"
        with safe_open(str(model / filename), framework="pt", device="cpu") as handle:
            expected = handle.get_tensor(key).float()
        actual = actual.detach().float().cpu()
        if not torch.equal(actual, expected):
            raise ValueError(f"Router checkpoint readback differs: {key}")
        hashes[suffix] = tensor_digest(actual)
    return hashes


class ResponseCapture:
    """Keep only source tokens that predict the fixed response continuation.

    Router position p belongs to input_ids[p], predicting input_ids[p+1].
    Full prefill is executed but only prefix-1 .. length-2 is retained.
    """

    def __init__(self, sample, layers):
        import torch

        self.sample = sample
        self.start = sample["prefix_length"] - 1
        self.stop = len(sample["input_ids"]) - 1
        self.layers = {layer: {} for layer in layers}
        self.offsets = {layer: 0 for layer in layers}
        self.counts = {layer: 0 for layer in layers}
        self.positions = torch.arange(self.start, self.stop)

    def record(self, layer, logits, indices, hidden, bias):
        import torch

        offset = self.offsets[layer]
        n = logits.shape[0]
        lo, hi = max(self.start - offset, 0), min(self.stop - offset, n)
        self.offsets[layer] += n
        if hi <= lo:
            return
        if not torch.equal(hidden[lo:hi].float(), hidden[lo:hi].bfloat16().float()):
            raise ValueError("Common-hidden capture would lose information when stored as BF16")
        tensors = {
            "logits": logits[lo:hi].detach().float().cpu(),
            "scores": (torch.sigmoid(logits[lo:hi].detach().float()) + bias.float()).cpu(),
            "indices": indices[lo:hi].detach().long().cpu(),
            "hidden": hidden.reshape(n, -1)[lo:hi].detach().to(dtype=torch.bfloat16).cpu(),
        }
        for name, tensor in tensors.items():
            self.layers[layer].setdefault(name, []).append(tensor)
        self.counts[layer] += hi - lo

    def finish(self, metadata):
        import torch

        expected = self.stop - self.start
        if any(count != expected for count in self.counts.values()):
            raise ValueError(f"Router capture coverage mismatch: {self.counts}, expected={expected}")
        return {
            "metadata": metadata,
            "sample": self.sample,
            "positions": self.positions,
            "layers": {
                layer: {name: torch.cat(parts) for name, parts in tensors.items()}
                for layer, tensors in self.layers.items()
            },
        }
