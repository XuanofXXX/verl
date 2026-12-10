import argparse
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

SPEC = importlib.util.spec_from_file_location(
    "ling3_router_ablation", Path(__file__).parents[2] / "scripts/analysis/ling3_router_ablation.py"
)
ablation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ablation)


def checkpoint(path, tensors, groups):
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"architectures": ["BailingMoeV3ForCausalLM"]}))
    weight_map = {}
    for number, keys in enumerate(groups):
        name = f"model-{number}.safetensors"
        save_file({key: tensors[key] for key in keys}, str(path / name))
        weight_map.update({key: name for key in keys})
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))


def test_router_swap_handles_mixed_shards_without_duplicate_or_stale_keys(tmp_path):
    router = "model.layers.1.mlp.gate.weight"
    bias = "model.layers.1.mlp.gate.expert_bias"
    expert = "model.layers.1.mlp.experts.0.gate_proj.weight"
    shared = "model.layers.1.mlp.shared_experts.down_proj.weight"
    a = {
        router: torch.ones(2, 3, dtype=torch.bfloat16),
        bias: torch.tensor([0.1, 0.2]),
        expert: torch.full((2, 3), 3, dtype=torch.bfloat16),
        shared: torch.ones(2, 3),
    }
    b = {key: tensor + 4 for key, tensor in a.items()}
    checkpoint(tmp_path / "base", a, [[router, bias, expert], [shared]])
    checkpoint(tmp_path / "donor", b, [[router, shared], [bias, expert]])
    args = argparse.Namespace(
        base=tmp_path / "base",
        donor=tmp_path / "donor",
        output=tmp_path / "out",
        components=["router_weight", "router_bias"],
        layers=None,
        config_source=None,
    )
    ablation.compose(args)
    actual = {}
    for file in (tmp_path / "out").glob("*.safetensors"):
        with safe_open(file, framework="pt") as f:
            for key in f.keys():
                assert key not in actual
                actual[key] = f.get_tensor(key)
    assert set(actual) == set(a)
    for key in a:
        assert torch.equal(actual[key], b[key] if key in {router, bias} else a[key])
        assert actual[key].dtype == a[key].dtype
    assert not (tmp_path / "out/model-0.safetensors").is_symlink()
    assert (tmp_path / "out/model-1.safetensors").is_symlink()
    source = ablation.Checkpoint(tmp_path / "base")
    assert torch.equal(source.get(router), a[router])
    source.close()
    with pytest.raises(ValueError, match="overwrite"):
        ablation.compose(args)


def test_layer_selection_and_identical_control(tmp_path):
    a = {f"model.layers.{layer}.mlp.gate.weight": torch.ones(2, 3) for layer in (1, 2)}
    b = {key: value + 1 for key, value in a.items()}
    checkpoint(tmp_path / "base", a, [list(a)])
    checkpoint(tmp_path / "donor", b, [list(b)])
    args = argparse.Namespace(
        base=tmp_path / "base",
        donor=tmp_path / "donor",
        output=tmp_path / "out",
        components=["router_weight"],
        layers=[2],
        config_source=None,
    )
    ablation.compose(args)
    result = ablation.Checkpoint(tmp_path / "out")
    assert torch.equal(result.get("model.layers.1.mlp.gate.weight"), a["model.layers.1.mlp.gate.weight"])
    assert torch.equal(result.get("model.layers.2.mlp.gate.weight"), b["model.layers.2.mlp.gate.weight"])
    result.close()
    args.donor = args.base
    args.output = tmp_path / "control"
    ablation.compose(args)
    assert (args.output / "model-0.safetensors").is_symlink()


def test_export_config_normalization_rejects_architecture_change():
    original = dict(
        architectures=["BailingMoeV3ForCausalLM"],
        model_type="bailing_hybrid",
        hidden_size=1536,
        partial_rotary_factor=0.5,
        rope_theta=6000000,
        torch_dtype="bfloat16",
    )
    exported = {k: v for k, v in original.items() if k not in {"model_type", "torch_dtype"}}
    exported.update(
        dtype="bfloat16",
        bos_token_id=156891,
        rope_parameters=dict(partial_rotary_factor=0.5, rope_theta=6000000, rope_type="default"),
    )
    original["rope_scaling"] = None
    assert ablation.architecture_config(original) == ablation.architecture_config(exported)
    exported["hidden_size"] = 3072
    assert ablation.architecture_config(original) != ablation.architecture_config(exported)
