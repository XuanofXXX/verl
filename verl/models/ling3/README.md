# Ling-3.0-tiny with native Megatron Bridge

This extension registers `BailingMoeV3ForCausalLM` / `bailing_hybrid` with NVIDIA
AutoBridge when `verl.models.mcore.bridge` is imported by the V1 engine.
It targets the configuration and checkpoint layout of `inclusionAI/Ling-3.0-tiny`.
It does not require AReaL's separate `mbridge` package or changes to site-packages.

## Native upstream backend (2026-11-06)

With the optional pins in `requirements-ling3-native.txt`, AutoBridge selects
the upstream HybridModel implementation adapted from Bridge PR #5603. See
[`upstream/README.md`](upstream/README.md) for provenance, runtime pins, conversion
details, and tests. The V1 engine uses packed unfused forward for this backend.
Score-centering still requires TP=1, independently of model parallel support.

The descriptions and 2026-10-30 validation below concern the legacy GPTModel
backend, retained for environments without native MCore KDA. Its old MCore
checkpoints are not interchangeable with native HybridModel checkpoints.

## Legacy implementation

- `attention.py`: three KDA layers followed by one gated MLA layer. KDA uses
  FLA's differentiable chunk and causal-convolution kernels, including for short
  sequences. MLA uses FlashAttention-2 with interleaved RoPE and head-wise gates.
  Packed samples reset convolution state, recurrent state, and RoPE positions.
- `../mcore/ling3_bridge.py`: GPTModel provider with standard Megatron dense/MoE
  layers, sigmoid grouped routing, fixed expert bias, shared experts, and SiLU.
  Attention weights retain HF names and shapes. Bridge handles loading and
  exporting the dense, shared, and grouped expert weights in both directions.
- `checkpoint.py`: reads safetensors headers and checks every weight name and
  shape; `--bridge` also checks native provider selection and both mapping directions.

Initial scope is BF16, TP=CP=PP=ETP=1, with expert/data parallelism. Sequence
parallelism, MTP, FP8/FP4, arbitrary masks, KV-cache inference, selective
recomputation, and CUDA graphs are unsupported and rejected. Full-layer
recomputation is supported. Generation remains in standalone vLLM.

## Environment and checks

Use the existing `.venv` from the repository root. Development targets
Megatron Core 0.19.2, Megatron Bridge 0.6.2, Torch 2.13/cu130, vLLM 0.29,
Transformer Engine 2.16.1, FlashAttention 2.8.3, and FLA 0.5.2.
CUDA extensions must be built against the actual Torch/CUDA versions and must
also support the training image's GLIBC/libstdc++ versions.

The local `.venv` was repaired on 2026-10-30: TE 2.16.1 was rebuilt from the
local source tag against Torch 2.13/CUDA 13, targeting SM80/SM90 and the host's
GLIBC 2.34. FlashAttention 2.8.3 now uses the Torch 2.13 wheel; FlashInfer Python
and cubin are both 0.6.18, with version checking enabled. A compatible GCC 12
C++ runtime is stored beside the shared Python interpreter. The system GLIBC
was not replaced.

Build/install scripts, wheels and validation logs are in the sibling directory
`../native-wheels/torch2.13-cu130` relative to the repository root. See its
`INSTALL.txt` before reinstalling. Dependencies and runtime caches live under
the shared `xiachunxuan` directory, including the large FlashInfer cubin payload.
The repository lockfile still selects the upstream TE wheel, whose GLIBC 2.38
requirement is incompatible with this host; `uv sync` can undo the local repair.

Ling scripts disable gradient-accumulation fusion because the output projection
otherwise requires an Apex extension. They also enable per-process Triton caches
through the environment's shared-cache startup helper: concurrent writes to the
same cache files on DolphinFS caused vLLM KDA warmup failures. NumPy is pinned to
2.3.5 so Numba can import alongside vLLM.

```bash
# No CUDA extension import required for the checkpoint header audit:
.venv/bin/python -m verl.models.ling3.checkpoint \
  --model models/inclusionAI/Ling-3.0-tiny

# Requires a working native Megatron/TE environment:
bash scripts/hope/math/ling3_grpo.sh --check

# CPU reference and script/Hydra checks:
.venv/bin/python -m pytest -q tests/models/test_ling3_attention_on_cpu.py \
  tests/scripts/test_ling3_grpo_on_cpu.py -k 'not cuda_kernel'

# Real attention kernels, then small-model native Bridge + V1 integration:
.venv/bin/python -m pytest -q tests/models/test_ling3_attention_on_cpu.py -k cuda_kernel
.venv/bin/python -m pytest -q tests/models/test_ling3_bridge_on_gpu.py
```

## Math experiment

`scripts/hope/math/ling3_grpo.sh` uses the shared training template and the same
math parquet files as `qwen35_grpo.sh`. Its default checkpoint is
`models/inclusionAI/Ling-3.0-tiny`; override `MODEL_PATH` for another location.
The training set was filtered using Qwen, so re-filter it for model-specific
comparisons.

The script configures V1 `separate_async`, one 8-GPU actor node (EP=8), and one
8-GPU rollout node (independent TP=1 replicas). It runs a five-step GRPO smoke
experiment, without KL/reference inference, routing replay, validation, or
checkpoint saving. Batch sizes, lengths, rollout count, and step count are
environment overrides. Actor recomputation is full/uniform, one layer at a time.

After dependency checks pass, submit using the existing cluster workflow:

```bash
cd scripts/hope
bash run.sh math/ling3_grpo.sh 2
```

No remote experiment is submitted by the checkpoint audit or test suite.
Multi-node EP=8 training still requires a separate cluster smoke run; the local
four-GPU test below covers EP=2 and actor-to-vLLM synchronization on one host.

For a local four-GPU integration run, use `tools/ling3_local_smoke.sh` from the
repository root with `CUDA_VISIBLE_DEVICES` set to four idle GPUs. This entry
starts its own Ray instance and never runs the shared template's host-wide Ray
cleanup. It assigns two GPUs to the EP=2 actor and two to TP=1 rollout replicas,
with two steps, batch 4, rollout n=2, and prompt/response limits of 256/64.
This small test uses FP32 gradients with BF16 Adam moments: FP32 moments exhausted
80 GB at the first optimizer update with only two actor GPUs. The eight-GPU actor
experiment keeps the default optimizer precision. Short, truncated math samples
exercise the integration and do not measure training quality.

## ALFWorld experiment

`scripts/hope/alfworld/ling3_grpo_alfworld.sh` selects `ppo_alfworld_trainer.yaml`
and the existing TextWorld agent. It uses the prepared ALFWorld Parquet files,
turns thinking and routing replay off, and keeps zero-success groups to avoid
stalling a new policy. Defaults are batch 32, minibatch 16, rollout n=8, 500 steps,
prompt/response budgets 4096/16384, and the agent's 50 turns / 128 tokens per
action. Observations count toward the response budget but carry no policy loss.
Validation runs every 15 steps; checkpoint saving runs every 50 steps.

The default allocation is one eight-GPU EP=8 actor node and one eight-GPU rollout
node with TP=1 replicas. Submit from the repository root with:

```bash
bash scripts/hope/run.sh alfworld/ling3_grpo_alfworld.sh 2
```

ALFWorld environment tests, Ling's non-thinking multi-turn token/mask/logprob
checks, and the script's Hydra configuration were validated locally. A complete
ALFWorld GPU training run has not been submitted or validated.

## Local verification (2026-10-30)

- Real checkpoint: all 9,283 tensors in 32 shards have the expected names and
  shapes; native AutoBridge resolves every mapping in both directions.
- CPU tests cover independent MLA equations and parameter gradients, packed
  sample isolation for both attention types, FP32 KDA gates, unsupported
  configurations, and the script's V1 Hydra configuration.
- CUDA tests compare actual FLA/FlashAttention forward and input gradients with
  CPU references, using the checkpoint's 128-dimensional KDA and 192-dimensional
  MLA heads.
- A four-layer Megatron model loads and exports every synthetic HF weight
  exactly, runs V1's packed log-prob/entropy forward, backpropagates through all
  trainable parameters with full-layer recomputation, and exports updated weights.

The real checkpoint audit, two CUDA attention tests, and one native Bridge/V1
GPU integration test were rerun successfully in the repaired `.venv`, without
a temporary library overlay, GLIBC loader, or FlashInfer version-check bypass.
Additional smoke checks passed for TE fused RMSNorm/linear forward and backward,
FlashInfer causal prefill and FlashAttention against PyTorch SDPA, vLLM native
extension imports, and Ling architecture registration.

The full local checkpoint subsequently completed two V1 GRPO steps on physical
GPUs 4-7: two EP=2 actor GPUs and two TP=1 rollout GPUs. Generation, log-prob
recomputation, backward, BF16-moment Adam steps, and NCCL weight synchronization
completed with exit code 0. Step 2 took 14.84 seconds, with 47.93 GiB peak PyTorch
allocation. The rollout/actor probability correlation was 0.9992 on that batch.
All responses hit the 64-token cap and received the same reward (-1), producing
zero GRPO advantages and gradients; this checks execution, not learning progress.
The separate TE optimizer smoke check used nonzero FP32 gradients and confirmed
parameter changes with BF16 moments. Logs, config, environment snapshot, and
earlier failed attempts are in `output/ling3_local_smoke_20261030`.

Multi-node EP=8 training remains unverified. The shared training template was
not changed by this repair or local validation.
