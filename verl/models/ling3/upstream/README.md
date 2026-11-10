# Native Ling3 Bridge

The four `bailing_moe3_*.py` files are adapted from NVIDIA-NeMo/Megatron-Bridge
[PR #5603](https://github.com/NVIDIA-NeMo/Megatron-Bridge/pull/5603), commit
`62cfaba632806c872516558b4a8b385b817fb29d`. Their NVIDIA copyright and Apache-2.0
headers are retained. The corresponding mapping tests are adapted in
`tests/models/test_ling3_upstream_bridge_on_cpu.py`.

Use Bridge 0.6.2 with MCore dev commit
`4d197408bfd8513289cc69a9112f37798e6fdd4c` (package version **0.19.0**).
The release number alone does not identify native KDA support: the previous
0.19.2 release does not contain this implementation. The optional pins live in
`requirements-ling3-native.txt`; the general-purpose project lock is unchanged.
An unrestricted `uv sync` restores the general-purpose stack instead. Install
only these two packages into the existing environment:

```bash
uv --no-config pip install --python .venv/bin/python --no-deps -r requirements-ling3-native.txt
```

Local adaptations:

- Import the conversion modules from verl, without patching Bridge site-packages.
- Use HF's fixed `1e-6` epsilon for MLA latent norms.
- Freeze the checkpoint router bias during RL (`moe_router_bias_update_rate=0`),
  matching the legacy provider.
- Keep the HF fused RMSNorm/sigmoid-gate rounding in KDA while inheriting MCore's
  projections, packed input handling, TP, and CP implementation.
- Register the native provider when MCore has KDA; retain the legacy provider
  for older environments. Native capability checks still reject incompatible
  Core APIs rather than silently using the wrong model layout.
- Disable GPTModel-only fused forward in the V1 engine for native Ling3.

The native HybridModel has two physical positions per HF decoder layer
(attention, then MLP): Tiny has 48 positions, Flash 84. Checkpoint conversion
maps these positions back to HF logical layer numbers. Existing legacy MCore
checkpoints cannot be assumed compatible; start from HF weights or convert
with their original provider. Module-indexed diagnostics now use physical
HybridModel positions.

Score-centering still requires actor TP=1. Native model TP support does not
remove that loss-level constraint. Bridge's standalone `training_log()` and
`track_moe_metrics()` are not called by verl's V1 trainer.

Validation commands (select idle GPUs):

```bash
.venv/bin/python -m pytest -q tests/models/test_ling3_upstream_bridge_on_cpu.py
CUDA_VISIBLE_DEVICES=4 .venv/bin/python -m pytest -q tests/models/test_ling3_bridge_on_gpu.py
CUDA_VISIBLE_DEVICES=6,7 LING3_TEST_CP=2 .venv/bin/python -m torch.distributed.run \
  --standalone --nproc_per_node=2 -m pytest -q tests/models/test_ling3_bridge_on_gpu.py
.venv/bin/python -m verl.models.ling3.checkpoint --model models/inclusionAI/Ling-3.0-tiny --bridge
```

These tests exercise conversion and V1 packed forward/backward with the
score-centering loss, DDP gradient synchronization, an Adam optimizer step,
and export of changed weights. They do not establish
full-size RL convergence or Flash runtime support.
