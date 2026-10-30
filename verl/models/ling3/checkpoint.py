# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checkpoint audit; --bridge additionally checks the installed Bridge.

python -m verl.models.ling3.checkpoint --model /path/to/Ling-3.0-tiny [--bridge]
Only safetensors headers are read; the 16 GB weights are not loaded into RAM.
"""

import argparse
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import torch

from .attention import Ling3KDA, Ling3MLA, is_kda_layer
from .config import validate_hf_config


def expected_shapes(hf):
    hidden = hf["hidden_size"]
    shapes = {
        "model.word_embeddings.weight": (hf["vocab_size"], hidden),
        "lm_head.weight": (hf["vocab_size"], hidden),
        "model.norm.weight": (hidden,),
    }
    for index in range(hf["num_hidden_layers"]):
        prefix = f"model.layers.{index}"
        shapes[f"{prefix}.input_layernorm.weight"] = (hidden,)
        shapes[f"{prefix}.post_attention_layernorm.weight"] = (hidden,)
        with torch.device("meta"):
            cls = Ling3KDA if is_kda_layer(index, hf) else Ling3MLA
            attn = cls(SimpleNamespace(ling_config=hf), index + 1)
        shapes.update({f"{prefix}.attention.{name}": tuple(p.shape) for name, p in attn.named_parameters()})
        mlps = [(f"{prefix}.mlp", hf["intermediate_size"])]
        if index >= hf["first_k_dense_replace"]:
            shapes[f"{prefix}.mlp.gate.weight"] = (hf["num_experts"], hidden)
            shapes[f"{prefix}.mlp.gate.expert_bias"] = (hf["num_experts"],)
            mlps = [(f"{prefix}.mlp.experts.{e}", hf["moe_intermediate_size"]) for e in range(hf["num_experts"])]
            mlps.append((f"{prefix}.mlp.shared_experts", hf["moe_shared_expert_intermediate_size"]))
        for name, width in mlps:
            shapes.update(
                {
                    f"{name}.gate_proj.weight": (width, hidden),
                    f"{name}.up_proj.weight": (width, hidden),
                    f"{name}.down_proj.weight": (hidden, width),
                }
            )
    return shapes


def audit_checkpoint(model_path):
    root = Path(model_path)
    hf = json.loads((root / "config.json").read_text())
    validate_hf_config(hf)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    expected = expected_shapes(hf)
    if set(index) != set(expected):
        raise ValueError(
            f"Checkpoint tensor mismatch: missing={sorted(set(expected) - set(index))[:10]}, "
            f"unexpected={sorted(set(index) - set(expected))[:10]}"
        )
    headers = {}
    for shard in sorted(set(index.values())):
        path = root / shard
        with path.open("rb") as stream:
            size = struct.unpack("<Q", stream.read(8))[0]
            headers[shard] = json.loads(stream.read(size))
        end = max(v["data_offsets"][1] for k, v in headers[shard].items() if k != "__metadata__")
        if path.stat().st_size != 8 + size + end:
            raise ValueError(f"Truncated or malformed safetensors shard: {path}")
    for name, shape in expected.items():
        record = headers[index[name]][name]
        if tuple(record["shape"]) != shape:
            raise ValueError(f"Shape mismatch for {name}: checkpoint={record['shape']}, model={shape}")
    print(f"Checkpoint OK: {len(index)} tensors, {len(headers)} shards; every name and shape accounted for")
    return hf, index


def audit_bridge(model_path, index):
    from verl.models.mcore.bridge import AutoBridge

    bridge = AutoBridge.from_hf_pretrained(str(model_path), trust_remote_code=True)
    provider = bridge.to_megatron_provider(load_weights=False)
    registry = bridge._model_bridge.mapping_registry()
    missing = [name for name in index if registry.hf_to_megatron_lookup(name) is None]
    if missing:
        raise ValueError(f"Missing HF -> Megatron mappings: {missing[:10]}")
    for name in index:
        mapping = registry.hf_to_megatron_lookup(name)
        reverse = registry.megatron_to_hf_lookup(mapping.megatron_param)
        targets = [reverse.hf_param] if isinstance(reverse.hf_param, str) else reverse.hf_param.values()
        if name not in targets:
            raise ValueError(f"Mapping does not round-trip: {name} -> {mapping.megatron_param} -> {targets}")
    print(
        f"Bridge OK: {type(provider).__name__}, {provider.num_layers} layers; all mappings resolve in both directions"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--bridge", action="store_true")
    args = parser.parse_args()
    _, index = audit_checkpoint(args.model)
    if args.bridge:
        audit_bridge(args.model, index)


if __name__ == "__main__":
    main()
