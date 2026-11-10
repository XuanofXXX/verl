# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Run with an explicitly selected idle GPU; no optimizer, Ray, or training.

python -m tools.router_margin.run prepare --model ... --rollouts ... --data ... --out ...
CUDA_VISIBLE_DEVICES=0 python -m tools.router_margin.run vllm --out ...
CUDA_VISIBLE_DEVICES=0 python -m tools.router_margin.run megatron --out ...
python -m tools.router_margin.analyze --out ...
"""

import argparse
import json
import os
from pathlib import Path

from .common import ResponseCapture, check_router_weights, checkpoint_identity, digest, write_json


def prepare(args):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    model = Path(args.model).resolve()
    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    rows = [json.loads(line) for line in Path(args.rollouts).read_text().splitlines()]
    prompts = pq.read_table(args.data, columns=["prompt"]).to_pylist()
    samples = []
    cases = [tuple(map(int, item.split(":"))) for item in args.case] if args.case else [(104, 0), (104, 8192), (36, 0)]
    for line, offset in cases:
        if not 1 <= line <= len(rows) or offset < 0:
            raise ValueError("Cases require a valid one-based rollout line and a nonnegative response offset")
        row = rows[line - 1]
        candidates = [p["prompt"] for p in prompts if p["prompt"][-1]["content"] in row["input"]]
        if len(candidates) != 1:
            raise ValueError(f"Expected unique original prompt for rollout line {line}, got {len(candidates)}")
        prompt_ids = tok.apply_chat_template(
            candidates[0], tokenize=True, return_dict=False, add_generation_prompt=True, enable_thinking=True
        )
        if tok.decode(prompt_ids, skip_special_tokens=True) != row["input"]:
            raise ValueError("Original prompt does not reproduce the rollout template")
        response = tok.encode(row["output"], add_special_tokens=False)
        if len(response) < offset + args.tokens:
            raise ValueError("Insufficient fixed response tokens")
        ids = prompt_ids + response[: offset + args.tokens]
        sample = {
            "id": f"line{line}_offset{offset}",
            "input_ids": ids,
            "prefix_length": len(prompt_ids) + offset,
            "original_prompt_length": len(prompt_ids),
            "response_offset": offset,
            "source_rollout_line": line,
            "ground_truth": row["gts"],
            "tokens_sha256": digest(ids),
        }
        samples.append(sample)
    cfg = json.loads((model / "config.json").read_text())
    write_json(
        Path(args.out) / "manifest.json",
        {
            "model": str(model),
            "checkpoint_identity": checkpoint_identity(model),
            "checkpoint_label": args.checkpoint_label,
            "source_rollouts": str(Path(args.rollouts).resolve()),
            "sequence_note": (
                "Original prompts reconstructed exactly; decoded rollout responses re-tokenized once "
                "and fixed for both engines."
            ),
            "config": {k: cfg[k] for k in ["num_experts", "num_experts_per_tok", "n_group", "topk_group"]},
            "samples": samples,
        },
    )
    print("Prepared", [(s["id"], s["prefix_length"], len(s["input_ids"])) for s in samples], flush=True)


def run_vllm(out, manifest):
    from vllm import LLM, SamplingParams

    model = manifest["model"]
    max_len = max(len(s["input_ids"]) for s in manifest["samples"])
    llm = LLM(
        model=model,
        tokenizer=model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enforce_eager=True,
        compilation_config={"mode": 0},
        gpu_memory_utilization=0.65,
        max_model_len=max_len + 16,
        max_num_seqs=1,
        max_num_batched_tokens=max_len + 16,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        seed=42,
        logits_processors=["tools.router_margin.vllm_hooks:FixedTokensProcessor"],
        worker_extension_cls="tools.router_margin.vllm_hooks.MarginCaptureExtension",
    )
    for sample in manifest["samples"]:
        target = out / f"vllm_{sample['id']}.pt"
        llm.collective_rpc("begin_margin_capture", args=(sample, model, str(target)))
        prefix = sample["prefix_length"]
        continuation = sample["input_ids"][prefix:]
        params = SamplingParams(
            temperature=0,
            max_tokens=len(continuation),
            ignore_eos=True,
            extra_args={"margin_fixed_tokens": continuation},
        )
        result = llm.generate([{"prompt_token_ids": sample["input_ids"][:prefix]}], params, use_tqdm=False)[0]
        if list(result.outputs[0].token_ids) != continuation:
            raise ValueError("vLLM did not follow fixed tokens")
        print(llm.collective_rpc("end_margin_capture"), flush=True)


def run_megatron(out, manifest):
    import torch
    import torch.distributed as dist
    from tensordict import TensorDict

    from verl.models.mcore.util import preprocess_thd_engine
    from verl.trainer.config import CheckpointConfig
    from verl.utils import tensordict_utils as tu
    from verl.utils.megatron_utils import unwrap_model
    from verl.workers.config import HFModelConfig, McoreEngineConfig, McoreOptimizerConfig
    from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead

    torch.cuda.set_device(0)
    rendezvous = out / f"rendezvous_{os.getpid()}"
    dist.init_process_group("nccl", init_method=f"file://{rendezvous}", rank=0, world_size=1)
    try:
        engine = MegatronEngineWithLMHead(
            HFModelConfig(path=manifest["model"], trust_remote_code=True, enable_gradient_checkpointing=False),
            McoreEngineConfig(
                forward_only=True,
                sequence_parallel=False,
                expert_tensor_parallel_size=1,
                use_fused_kernels=True,
                override_transformer_config={
                    "moe_router_fusion": False,
                    "gradient_accumulation_fusion": False,
                    "recompute_granularity": None,
                },
            ),
            McoreOptimizerConfig(lr=1e-6),
            CheckpointConfig(),
        )
        engine.initialize()
        routers, checks, gate_inputs = {}, {}, {}
        capture = None
        for chunk in engine.module:
            for module in unwrap_model(chunk).modules():
                if type(module).__name__ != "TopKRouter":
                    continue
                layer = module.layer_number - 1
                routers[layer] = module
                checks[layer] = check_router_weights(manifest["model"], layer, module.weight, module.expert_bias)
                gate_original = module.gating

                def gating(hidden, _original=gate_original, _layer=layer):
                    if capture is not None:
                        gate_inputs[_layer] = hidden
                    return _original(hidden)

                module.gating = gating
                original = module.routing

                def routing(logits, *args, _original=original, _layer=layer, _module=module, **kwargs):
                    probs, mapping = _original(logits, *args, **kwargs)
                    if capture is not None:
                        k = manifest["config"]["num_experts_per_tok"]
                        if not (mapping.sum(-1) == k).all():
                            raise ValueError("Unexpected expert capacity/dropout")
                        indices = mapping.nonzero(as_tuple=False)[:, 1].reshape(-1, k)
                        capture.record(
                            _layer,
                            logits.reshape(-1, mapping.shape[-1]),
                            indices,
                            gate_inputs.pop(_layer),
                            _module.expert_bias,
                        )
                    return probs, mapping

                module.routing = routing
        if len(routers) != 23:
            raise ValueError(f"Expected 23 routers, got {sorted(routers)}")
        metadata = {
            "engine": "megatron_v1_packed_forward",
            "checkpoint": manifest["model"],
            "checkpoint_identity": checkpoint_identity(manifest["model"]),
            "weight_checks": checks,
            "fp32_matmul_precision": torch.get_float32_matmul_precision(),
            "world_size": 1,
            "optimizer_updates": 0,
            "scores": "CUDA torch.sigmoid(native FP32 logits) + native expert_bias",
        }
        for sample in manifest["samples"]:
            capture = ResponseCapture(sample, routers)
            ids = torch.tensor(sample["input_ids"], dtype=torch.long)
            # Validate packed positions: TP=CP=1, one sequence, optional tail padding only.
            nested_positions = torch.nested.as_nested_tensor(
                [torch.arange(1, len(ids) + 1, device="cuda")[:, None]], layout=torch.jagged
            )
            packed_positions = preprocess_thd_engine(nested_positions, cp_layout="zigzag")[0].flatten() - 1
            if not torch.equal(packed_positions[: len(ids)], torch.arange(len(ids), device="cuda")):
                raise ValueError("Packed token layout is not contiguous")
            data = TensorDict(
                {
                    "input_ids": torch.nested.as_nested_tensor([ids], layout=torch.jagged),
                    "loss_mask": torch.nested.as_nested_tensor(
                        [torch.ones_like(ids, dtype=torch.bool)], layout=torch.jagged
                    ),
                },
                batch_size=[1],
            )
            tu.assign_non_tensor(
                data, temperature=1.0, use_dynamic_bsz=False, micro_batch_size_per_gpu=1, calculate_entropy=False
            )
            with engine.eval_mode(), torch.no_grad():
                engine.infer_batch(data)
            payload = capture.finish(metadata)
            torch.save(payload, out / f"megatron_{sample['id']}.pt")
            capture = None
            # Same vLLM hidden states, exact checkpoint router weights/bias, native MCore gate + selector.
            v = torch.load(out / f"vllm_{sample['id']}.pt", weights_only=True)
            local = {}
            with torch.no_grad():
                for layer, router in routers.items():
                    hidden = v["layers"][layer]["hidden"].cuda()
                    logits = router.gating(hidden)
                    probs, mapping = router.routing(logits)
                    k = manifest["config"]["num_experts_per_tok"]
                    local[layer] = {
                        "logits": logits.float().cpu(),
                        "scores": (torch.sigmoid(logits.float()) + router.expert_bias.float()).cpu(),
                        "indices": mapping.nonzero(as_tuple=False)[:, 1].reshape(-1, k).cpu(),
                        "hidden": hidden.cpu(),
                    }
            torch.save(
                {
                    "metadata": metadata | {"engine": "megatron_on_vllm_hidden"},
                    "sample": sample,
                    "positions": v["positions"],
                    "layers": local,
                },
                out / f"common_hidden_{sample['id']}.pt",
            )
            print("MCORE_CAPTURE_DONE", sample["id"], flush=True)
    finally:
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "vllm", "megatron"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--model")
    parser.add_argument("--rollouts")
    parser.add_argument("--data")
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument(
        "--case", action="append", help="One-based rollout line:response offset; repeat for multiple cases"
    )
    parser.add_argument("--checkpoint-label", default="Ling-3.0-tiny fixed checkpoint")
    args = parser.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        if args.tokens <= 0:
            raise ValueError("--tokens must be positive")
        prepare(args)
        return
    if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise ValueError("Select exactly one idle GPU with CUDA_VISIBLE_DEVICES")
    manifest = json.loads((args.out / "manifest.json").read_text())
    if checkpoint_identity(manifest["model"]) != manifest["checkpoint_identity"]:
        raise ValueError("Checkpoint files changed after preparation")
    if args.mode == "vllm":
        run_vllm(args.out, manifest)
    else:
        run_megatron(args.out, manifest)
    if checkpoint_identity(manifest["model"]) != manifest["checkpoint_identity"]:
        raise ValueError("Checkpoint files changed during capture")


if __name__ == "__main__":
    main()
