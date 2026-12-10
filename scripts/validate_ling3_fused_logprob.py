# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Compare full-checkpoint Ling3 logprob paths under torchrun, without updating weights.

Example (select idle GPUs explicitly):
    CUDA_VISIBLE_DEVICES=4,5,6,7 .venv/bin/torchrun --standalone --nproc-per-node=4 \
        -m scripts.validate_ling3_fused_logprob --model models/inclusionAI/Ling-3.0-tiny \
        --output-dir output/ling3_fused_validation --cp 4 --ep 4
"""

import argparse
import gc
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.distributed.finalize_model_grads import finalize_model_grads
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

import verl.models.mcore  # noqa: F401 -- optional-kernel compatibility before Bridge imports
from verl.models.mcore.bridge import AutoBridge
from verl.models.mcore.model_forward import gptmodel_forward_model_engine
from verl.models.mcore.model_forward_fused import (
    fused_forward_model_engine,
    patch_fused_forward,
    unpatch_fused_forward,
)
from verl.utils.megatron.tensor_parallel import vocab_parallel_log_probs_from_logits
from verl.utils.megatron_utils import unwrap_model


def emit(event, **details):
    """Flush rank-local progress so compilation/loading is visible in the log."""
    print(json.dumps({"rank": dist.get_rank(), "event": event, **details}), flush=True)


def inputs(tokens, vocab_size):
    """Use two uneven packed sequences and a fixed signed, response-only loss."""
    generator = torch.Generator().manual_seed(123)
    lengths = [tokens // 2 - 7, tokens - (tokens // 2 - 7)]
    rows = [torch.randint(0, vocab_size, (length,), generator=generator, device="cpu") for length in lengths]
    ids = torch.nested.nested_tensor([row.cuda() for row in rows], layout=torch.jagged)
    weights = torch.randn(tokens, generator=generator).cuda()
    offset = 0
    for length in lengths:
        weights[offset : offset + length // 4] = 0
        weights[offset + length - 1] = 0
        offset += length
    return ids, weights / (weights != 0).sum()


def run_pass(model, ids, weights, fused, temperature):
    """Measure one synchronized forward/backward including DDP gradient finalization."""
    (patch_fused_forward if fused else unpatch_fused_forward)(model)
    model.zero_grad_buffer()
    gc.collect()
    torch.cuda.empty_cache()
    dist.barrier()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_allocated = torch.cuda.memory_allocated()
    started = time.monotonic()
    model_parallel_cuda_manual_seed(17)
    emit("pass_start", fused=fused, tokens=weights.numel())

    if fused:
        output = fused_forward_model_engine()(model, ids, ids, {}, temperature, False, 0)
    else:

        def process(logits, label):
            # Match V1's unfused actor temperature rounding and MCore CE path.
            logits.div_(torch.tensor(temperature, dtype=logits.dtype, device=logits.device))
            return {"log_probs": vocab_parallel_log_probs_from_logits(logits, label)}

        output = gptmodel_forward_model_engine(
            model, ids, {}, logits_processor=process, logits_processor_args={"label": ids}, data_format="thd"
        )

    log_probs = output["log_probs"].values()
    forward_peak = torch.cuda.max_memory_allocated()
    emit("forward_complete", fused=fused, tokens=weights.numel(), seconds=time.monotonic() - started)
    loss = -(log_probs * weights).sum()
    log_probs_cpu = log_probs.detach().cpu()
    loss_value = loss.detach().item()
    loss.backward()
    finalize_model_grads([model])
    torch.cuda.synchronize()
    stats = {
        "path": "fused" if fused else "unfused",
        "start_allocated_gib": start_allocated / 2**30,
        "forward_peak_allocated_gib": forward_peak / 2**30,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "seconds": time.monotonic() - started,
        "loss": loss_value,
    }
    del output, log_probs, loss
    emit("pass_complete", **stats)
    return log_probs_cpu, stats


def snapshot_gradients(model):
    """Keep reference gradients in host memory, outside measured CUDA peaks."""
    return {
        name: p.main_grad.detach().to(device="cpu", copy=True)
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def compare_gradients(model, reference):
    """Compare every trainable shard; count replicated parameters on rank zero only."""
    moments = torch.zeros(5, dtype=torch.float64, device="cuda")
    max_error = torch.zeros((), dtype=torch.float64, device="cuda")
    worst = []
    finite = True
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        actual = p.main_grad.detach().reshape(-1)
        expected = reference[name].reshape(-1)
        include = dist.get_rank() == 0 or not getattr(p, "allreduce", True)
        parameter_moments = torch.zeros(5, dtype=torch.float64, device="cuda")
        parameter_max = torch.zeros((), device="cuda")
        for start in range(0, actual.numel(), 1048576):
            a = actual[start : start + 1048576].float()
            b = expected[start : start + 1048576].to(device="cuda", dtype=torch.float32)
            difference = a - b
            parameter_moments += torch.stack(
                [
                    b.double().square().sum(),
                    a.double().square().sum(),
                    difference.double().square().sum(),
                    (a.double() * b.double()).sum(),
                    torch.isfinite(a).sum().double(),
                ]
            )
            parameter_max = torch.maximum(parameter_max, difference.abs().max())
        values = parameter_moments.tolist()
        finite &= values[4] == actual.numel()
        relative_l2 = (values[2] / max(values[0], 1e-30)) ** 0.5
        if values[0] > 1e-16:
            worst.append({"parameter": name, "relative_l2": relative_l2, "max_abs": parameter_max.item()})
        if include:
            moments += parameter_moments
            max_error = torch.maximum(max_error, parameter_max.double())
    dist.all_reduce(moments)
    dist.all_reduce(max_error, op=dist.ReduceOp.MAX)
    reference_norm, actual_norm, difference_norm, dot, _ = moments.tolist()
    return {
        "finite": finite,
        "relative_l2": (difference_norm / max(reference_norm, 1e-30)) ** 0.5,
        "cosine": dot / max((reference_norm * actual_norm) ** 0.5, 1e-30),
        "max_abs": max_error.item(),
        "reference_l2": reference_norm**0.5,
        "worst_parameters_on_rank": sorted(worst, key=lambda item: item["relative_l2"], reverse=True)[:8],
    }


def main():
    """Load the full checkpoint once, then compare paths without any optimizer."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cp", type=int, default=4)
    parser.add_argument("--ep", type=int, default=4)
    parser.add_argument("--tokens", type=int, nargs="+", default=[2048, 8192, 16384])
    parser.add_argument("--temperature", type=float, default=0.7)
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.set_num_threads(2)
    dist.init_process_group("nccl", timeout=timedelta(minutes=12))
    emit("loading_checkpoint", model=str(Path(args.model).resolve()), cp=args.cp, ep=args.ep)
    try:
        bridge = AutoBridge.from_hf_pretrained(args.model, trust_remote_code=True)
        provider = bridge.to_megatron_provider(load_weights=False)
        provider.apply_overrides_and_finalize(
            dtype=torch.bfloat16,
            overrides={
                "tensor_model_parallel_size": 1,
                "pipeline_model_parallel_size": 1,
                "context_parallel_size": args.cp,
                "expert_model_parallel_size": args.ep,
                "expert_tensor_parallel_size": 1,
                "moe_router_fusion": True,
                "moe_permute_fusion": True,
                "moe_router_dtype": "fp32",
                "recompute_granularity": "full",
                "recompute_method": "uniform",
                "recompute_num_layers": 1,
                "gradient_accumulation_fusion": True,
                "attention_dropout": 0.0,
                "hidden_dropout": 0.0,
            },
        )
        models = provider.provide_distributed_model(
            wrap_with_ddp=True,
            ddp_config=DistributedDataParallelConfig(
                use_distributed_optimizer=False, grad_reduce_in_fp32=True, overlap_grad_reduce=False
            ),
        )
        assert len(models) == 1
        model = models[0]
        bridge.load_hf_weights(models)
        raw_model = unwrap_model(model)
        model.train()
        configuration = {
            **vars(args),
            "dtype": "bfloat16",
            "gradient_accumulation_fusion": provider.gradient_accumulation_fusion,
            "recompute_granularity": provider.recompute_granularity,
            "recompute_method": provider.recompute_method,
            "recompute_num_layers": provider.recompute_num_layers,
            "model_class": type(raw_model).__name__,
            "physical_layers": len(raw_model.decoder.layers),
            "parameters_on_rank": sum(p.numel() for p in model.parameters()),
        }
        emit(
            "checkpoint_loaded",
            model_class=type(raw_model).__name__,
            layers=len(raw_model.decoder.layers),
            parameters_on_rank=sum(p.numel() for p in model.parameters()),
        )

        # Warm both paths before resetting allocator statistics for measurements.
        ids, weights = inputs(256, provider.vocab_size)
        for fused in (False, True):
            run_pass(model, ids, weights, fused, args.temperature)
        del ids, weights
        results = []
        for index, tokens in enumerate(args.tokens):
            ids, weights = inputs(tokens, provider.vocab_size)
            emit("case_start", tokens=tokens)
            expected, normal_stats = run_pass(model, ids, weights, False, args.temperature)
            reference_gradients = snapshot_gradients(model) if index == 0 else None
            actual, fused_stats = run_pass(model, ids, weights, True, args.temperature)
            difference = actual - expected
            case = {
                "tokens": tokens,
                "unfused": normal_stats,
                "fused": fused_stats,
                "logprob_max_abs": difference.abs().max().item(),
                "logprob_rms": difference.square().mean().sqrt().item(),
                "logprob_allclose": torch.allclose(actual, expected, atol=0.1, rtol=0.002),
                "saved_peak_allocated_gib": normal_stats["peak_allocated_gib"] - fused_stats["peak_allocated_gib"],
            }
            if reference_gradients is not None:
                case["gradients"] = compare_gradients(model, reference_gradients)
                del reference_gradients
            results.append(case)
            (output_dir / f"rank_{dist.get_rank()}.json").write_text(
                json.dumps({"config": configuration, "optimizer_steps": 0, "results": results}, indent=2) + "\n"
            )
            emit("case_complete", **case)
            del ids, weights, actual, expected, difference

        passed = all(case["logprob_allclose"] for case in results)
        gradient_result = results[0]["gradients"]
        passed &= (
            gradient_result["finite"] and gradient_result["relative_l2"] < 0.1 and gradient_result["cosine"] > 0.995
        )
        if not passed:
            raise AssertionError("Fused equivalence thresholds failed; inspect rank JSON results")
        emit("validation_passed", optimizer_steps=0)
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
