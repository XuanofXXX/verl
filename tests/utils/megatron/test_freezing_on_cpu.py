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


import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from torch import nn

from verl.utils.megatron.freezing import freeze_shared_experts

ROOT = Path(__file__).resolve().parents[3]


class ToyMoE(nn.Module):
    def __init__(self):
        super().__init__()
        self.upstream = nn.Linear(3, 3)
        self.router = nn.Linear(3, 3)
        self.experts = nn.Linear(3, 3)
        self.shared_experts = nn.Linear(3, 3)
        self.shared_experts.register_parameter("gate_weight", nn.Parameter(torch.ones(3)))

    def forward(self, x):
        x = self.upstream(x)
        return self.experts(x) + self.router(x) + self.shared_experts(x) * self.shared_experts.gate_weight


@pytest.mark.parametrize("container", [lambda m: m, lambda m: [m], lambda m: (m,)])
def test_freeze_preserves_weights_and_input_gradients(container, capsys):
    torch.manual_seed(42)
    moe = ToyMoE()
    # Match the nested language-model layout used by VLM providers too.
    model = nn.ModuleDict({"language_model": moe})
    wrapped = container(model)
    before = {name: p.detach().clone() for name, p in moe.named_parameters()}
    assert freeze_shared_experts(wrapped) is wrapped
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.1)
    moe(torch.ones(2, 3)).square().sum().backward()
    optimizer.step()
    for name, param in moe.named_parameters():
        if name.startswith("shared_experts."):
            assert not param.requires_grad
            assert param.grad is None
            torch.testing.assert_close(param, before[name], rtol=0, atol=0)
        else:
            assert param.requires_grad
            assert param.grad is not None
            assert not torch.equal(param, before[name])
    assert "including gates" in capsys.readouterr().out


def test_missing_shared_experts_fails():
    with pytest.raises(ValueError, match="no shared_experts parameters"):
        freeze_shared_experts(nn.Linear(3, 3))


def test_launcher_freeze_override_and_baseline_settings(tmp_path):
    hope = tmp_path / "scripts/hope"
    hope.mkdir(parents=True)
    bin_dir = tmp_path / ".venv/bin"
    bin_dir.mkdir(parents=True)
    (bin_dir / "python").symlink_to(sys.executable)
    (hope / "qwen3_30a3b_template.sh").write_text(
        """exec "$TEST_PYTHON" - "$@" <<'CAPTURE'
import json, os, sys
print(json.dumps({"args": sys.argv[1:], "prefix": os.environ["RUN_PREFIX"], "mode": os.environ["TRAINER_MODE"]}))
CAPTURE
"""
    )
    script = ROOT / "scripts/hope/alfworld/qwen35_grpo_alfworld_score_sync_freeze_shared_expert.sh"
    if not script.is_file():
        pytest.skip("Legacy ALFWorld launcher is local-only")
    result = subprocess.run(
        ["bash", str(script), "trainer.total_training_steps=2"],
        env=dict(os.environ, VERL_DIR=str(tmp_path), TEST_PYTHON=sys.executable),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    captured = json.loads(result.stdout.splitlines()[-1])
    assert captured["prefix"].endswith("freeze_shared_expert")
    assert captured["mode"] == "sync"
    with initialize_config_dir(config_dir=str(ROOT / "verl/trainer/config"), version_base=None):
        cfg = compose(config_name="ppo_alfworld_trainer", overrides=captured["args"])
    assert cfg.actor_rollout_ref.actor.megatron.override_mcore_model_config.moe_config.freeze_shared_experts
    assert cfg.actor_rollout_ref.rollout.score_centering_topk == 128
    assert cfg.actor_rollout_ref.rollout.engine_kwargs.vllm.max_logprobs == 128
    assert not cfg.actor_rollout_ref.model.use_fused_kernels
    assert cfg.trainer.total_training_steps == 2


@pytest.mark.parametrize("enabled", [False, True])
def test_megatron_provider_applies_freezing_before_ddp(monkeypatch, enabled):
    """Execute the V1 engine's factory with CPU stand-ins for Megatron dependencies."""
    import ast
    import types

    def stub_module(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub_module("verl.models.mcore.config_converter", get_hf_rope_theta=lambda cfg: 10000)
    stub_module(
        "verl.models.mcore.bridge",
        freeze_moe_router=lambda model: model,
        make_value_model=lambda *args: lambda model: model,
    )
    stub_module("megatron.bridge.training.utils.config_utils", create_ddp_config=lambda **kwargs: object())
    tree = ast.parse((ROOT / "verl/utils/megatron_utils.py").read_text())
    factory = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "make_megatron_module"
    )
    namespace = dict(
        McoreModuleWrapperConfig=object,
        PretrainedConfig=object,
        Any=object,
        get_hf_config_attr=getattr,
        get_model_config=lambda model: None,
        MLATransformerConfig=type,
    )
    exec(compile(ast.Module(body=[factory], type_ignores=[]), "megatron_utils.py", "exec"), namespace)
    model = ToyMoE()
    hooks = []

    def provide(**kwargs):
        assert kwargs["wrap_with_ddp"]
        chunks = [model]
        for hook in hooks:
            chunks = hook(chunks)
        # This is where the real provider wraps DDP and collects trainable parameters.
        assert model.shared_experts.weight.requires_grad is not enabled
        assert model.shared_experts.gate_weight.requires_grad is not enabled
        assert model.router.weight.requires_grad
        return chunks

    provider = types.SimpleNamespace(
        sequence_parallel=False,
        fp16=False,
        bf16=True,
        register_pre_wrap_hook=hooks.append,
        provide_distributed_model=provide,
    )
    wrap = types.SimpleNamespace(
        is_value_model=False,
        wrap_with_ddp=True,
        use_layer_wise_distributed_optimizer=False,
        use_megatron_fsdp=False,
        use_distributed_optimizer=True,
    )
    result, _ = namespace["make_megatron_module"](
        wrap_config=wrap,
        hf_config=types.SimpleNamespace(hidden_size=3),
        bridge=object(),
        provider=provider,
        override_model_config={"moe_config": {"freeze_shared_experts": enabled}},
    )
    assert result == [model]
