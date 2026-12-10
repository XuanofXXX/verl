# SPDX-License-Identifier: Apache-2.0
"""Time the V1 Megatron Actor on saved math completions under torchrun."""

import argparse
import hashlib
import json
import os
import random
import re
import statistics
import time
from pathlib import Path

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from verl.utils import hf_tokenizer
from verl.utils import tensordict_utils as tu
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions
from verl.workers.utils.padding import response_from_nested


def actor_with_offload(actor, mode):
    """Keep the experiment's Actor intact for the baseline, or select an offload policy."""
    if mode == "script":
        return actor
    cpu = re.fullmatch(r"cpu([1-9][0-9]?|100)", mode)
    if not cpu and mode not in {"none", "optimizer", "param", "param_optimizer"}:
        raise ValueError(
            f"Unknown offload mode {mode!r}. Use script, none, optimizer, param, param_optimizer or cpu1–cpu100"
        )
    fraction = int(cpu[1]) / 100 if cpu else 0.0
    return OmegaConf.merge(
        actor,
        {
            "megatron": {
                "param_offload": mode in {"param", "param_optimizer"},
                "optimizer_offload": mode in {"optimizer", "param_optimizer"},
            },
            "optim": {
                # Match the CPU Adam settings in qwen3_30a3b_template.sh.
                "use_precision_aware_optimizer": bool(cpu) or actor.optim.use_precision_aware_optimizer,
                "override_optimizer_config": {
                    "optimizer_cpu_offload": bool(cpu),
                    "optimizer_offload_fraction": fraction,
                },
            },
        },
    )


def configure_recompute(actor, mode):
    config = actor.megatron.override_transformer_config
    if mode.startswith("block"):
        config.recompute_granularity = "full"
        config.recompute_method = "block"
        config.recompute_num_layers = int(mode.removeprefix("block"))
    elif mode == "none":
        config.recompute_granularity = None
        config.recompute_method = None
        config.recompute_num_layers = None
        config.recompute_modules = []


def read_samples(path, size, config):
    # Sample lines before tokenizing so even a large rollout dump needs only one batch in RAM.
    rng = random.Random(42)
    lines = []
    with path.open() as stream:
        for i, line in enumerate(stream):
            if i < size:
                lines.append(line)
            else:
                index = rng.randrange(i + 1)
                if index < size:
                    lines[index] = line
    if len(lines) < size:
        raise ValueError(f"Requested {size} sequences but {path} contains only {len(lines)}")

    model = config.actor_rollout_ref.model
    tokenizer = hf_tokenizer(model.tokenizer_path or model.path, trust_remote_code=model.trust_remote_code)
    samples = []
    for line in lines:
        row = json.loads(line)
        prompt = tokenizer.encode(row["input"], add_special_tokens=False)[-config.data.max_prompt_length :]
        response = tokenizer.encode(row["output"], add_special_tokens=False)[: config.data.max_response_length]
        if not prompt or not response:
            raise ValueError("The sampled rollout must have nonempty input and output text")
        samples.append((prompt, response))
    return samples


def make_batch(samples, indices):
    fields = {k: [] for k in ("prompts", "responses", "input_ids", "response_mask", "advantages")}
    positions = []
    for index in indices:
        prompt, response = map(torch.tensor, samples[index])
        fields["prompts"].append(prompt)
        fields["responses"].append(response)
        fields["input_ids"].append(torch.cat((prompt, response)))
        positions.append(torch.arange(len(prompt) + len(response)))
        fields["response_mask"].append(torch.ones_like(response))
        # Fixed nonzero advantages exercise the PPO backward pass even for an all-wrong math group.
        fields["advantages"].append(torch.full(response.shape, 1.0 if index % 2 else -1.0))
    batch = tu.get_tensordict({k: torch.nested.as_nested_tensor(v, layout=torch.jagged) for k, v in fields.items()})
    # V1 text-only Qwen3.5 samples have identical text/t/h/w position channels.
    # Bridge uses these explicit positions to consume CP-local packed inputs and labels.
    batch["position_ids"] = torch.nested.nested_tensor_from_jagged(
        torch.cat(positions).expand(4, -1).contiguous(), offsets=batch["input_ids"].offsets(), jagged_dim=2
    )
    batch["loss_mask"] = batch["response_mask"]
    return batch


def timed_stage(function, batch):
    torch.cuda.synchronize()
    dist.barrier()
    start = time.perf_counter()
    output = function(batch)
    torch.cuda.synchronize()
    elapsed = torch.tensor(time.perf_counter() - start, dtype=torch.float64)
    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
    return output, elapsed.item()


def benchmark(config, args, samples, partitions, info):
    from megatron.core import parallel_state as mpu

    from verl.workers.engine_workers import ActorRolloutRefWorker

    actor = config.actor_rollout_ref.actor
    if dist.get_rank() == 0:
        print("Initializing Actor", flush=True)
    worker = ActorRolloutRefWorker(config.actor_rollout_ref, role="actor")
    worker.init_model()
    engine = worker.actor.engine
    expected = actor.megatron.override_transformer_config
    for key in ("recompute_granularity", "recompute_method", "recompute_num_layers"):
        if getattr(engine.tf_config, key) != expected.get(key):
            raise ValueError(
                f"Actor initialized with {key}={getattr(engine.tf_config, key)}, expected {expected.get(key)}"
            )
    batch = make_batch(samples, partitions[engine.get_data_parallel_rank()])
    tu.assign_non_tensor(batch, temperature=config.actor_rollout_ref.rollout.temperature)
    # PP=1. All TP/CP ranks in a DP replica train on its source rank's old log-probs.
    group = mpu.get_tensor_and_context_parallel_group()
    source = dist.get_global_rank(group, 0)
    assert engine.is_mp_src_rank_with_outputs() == (dist.get_rank() == source)
    offsets = batch["response_mask"].offsets()
    infer_batch = batch.exclude("advantages")
    tu.assign_non_tensor(infer_batch, compute_loss=False, calculate_entropy=True)
    tu.assign_non_tensor(
        batch,
        calculate_entropy=actor.calculate_entropy or actor.entropy_coeff != 0,
        global_batch_size=args.batch_size,
        mini_batch_size=args.batch_size,
        epochs=actor.ppo_epochs,
        seed=actor.data_loader_seed,
        dataloader_kwargs={"shuffle": actor.shuffle},
    )
    timings = []
    for step in range(1, args.warmup + args.steps + 1):
        if step == args.warmup + 1:
            torch.cuda.reset_peak_memory_stats()
        tu.assign_non_tensor(infer_batch, global_steps=step)
        tu.assign_non_tensor(batch, global_steps=step)
        if step == 1 and dist.get_rank() == 0:
            print("Actor warmup: compute_log_prob", flush=True)
        output, forward_s = timed_stage(worker.compute_log_prob, infer_batch.clone(False))
        if output is not None:
            values = response_from_nested(output["log_probs"], batch["response_mask"]).values().float().cuda()
        else:
            values = torch.empty(offsets[-1].item(), dtype=torch.float32, device="cuda")
        dist.broadcast(values, src=source, group=group)
        batch["old_log_probs"] = torch.nested.nested_tensor_from_jagged(values.cpu(), offsets=offsets)
        if step == 1 and dist.get_rank() == 0:
            print(f"Actor warmup: update_actor (compute_log_prob took {forward_s:.2f}s)", flush=True)
        output, update_s = timed_stage(worker.update_actor, batch.clone(False))
        if output is not None:
            norms = torch.as_tensor(tu.get(output, "metrics")["grad_norm"])
            if not torch.all(torch.isfinite(norms) & (norms > 0)):
                raise RuntimeError(f"Invalid Actor gradient norm {norms}")
        if step > args.warmup:
            timings.append((forward_s, update_s))
        if dist.get_rank() == 0:
            print(
                f"layout={args.layout} offload={info['offload_mode']} recompute={args.recompute} "
                f"step={step} warmup={step <= args.warmup} "
                f"old_log_prob_s={forward_s:.3f} update_s={update_s:.3f}",
                flush=True,
            )

    memory = torch.tensor(
        [torch.cuda.max_memory_allocated(), torch.cuda.memory_allocated(), torch.cuda.max_memory_reserved()],
        dtype=torch.int64,
    )
    dist.all_reduce(memory, op=dist.ReduceOp.MAX)
    if dist.get_rank() == 0:
        update = statistics.median(u for _, u in timings)
        total = statistics.median(f + u for f, u in timings)
        summary = dict(
            **info,
            measured_steps=args.steps,
            old_log_prob_s=statistics.median(f for f, _ in timings),
            update_s=update,
            actor_s=total,
            update_tokens_per_s=info["tokens"] / update,
            actor_tokens_per_s=info["tokens"] / total,
            peak_allocated_gib=memory[0].item() / 2**30,
            after_update_allocated_gib=memory[1].item() / 2**30,
            peak_reserved_gib=memory[2].item() / 2**30,
            cpu_threads_per_rank=torch.get_num_threads(),
            step_seconds=timings,
        )
        print("ACTOR_BENCH " + json.dumps(summary), flush=True)
        return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--layout", required=True, help="TP:EP:CP")
    parser.add_argument("--experiment", help="Source experiment script")
    parser.add_argument(
        "--recompute",
        choices=["script", "none", *(f"block{n}" for n in range(1, 41))],
        metavar="script|none|blockN",
        help="Inherit the script, disable recomputation, or recompute the first N of 40 Qwen3.5-35B layers.",
        default="script",
    )
    parser.add_argument(
        "--offload",
        nargs="+",
        default=["script"],
        help="script, none, param, optimizer, param_optimizer, or cpu1–cpu100",
    )
    parser.add_argument("--rollouts", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check and len(args.offload) != 1:
        parser.error("Run each offload mode in a fresh torchrun process group")
    config = OmegaConf.load(args.config)
    actor = config.actor_rollout_ref.actor
    configure_recompute(actor, args.recompute)
    engine = actor.megatron
    rollout = config.actor_rollout_ref.rollout
    world = config.trainer.nnodes * config.trainer.n_gpus_per_node
    tp, ep, cp = map(int, args.layout.split(":"))
    if min(tp, ep, cp, args.batch_size, args.steps) < 1 or args.warmup < 1:
        parser.error("Parallel sizes, batch size, measured steps and warmup steps must be positive")
    if (
        engine.pipeline_model_parallel_size != 1
        or world % (tp * cp)
        or world % (ep * engine.expert_tensor_parallel_size)
    ):
        parser.error(f"Incompatible layout {args.layout} for {world} GPUs with PP=1")
    dp = world // (tp * cp)
    if args.batch_size % dp:
        parser.error(f"Batch size {args.batch_size} must be divisible by DP={dp}")
    # Keep the same effective packed-token budget as the baseline on both passes.
    base_cp = engine.context_parallel_size
    actor.ppo_max_token_len_per_gpu = (actor.ppo_max_token_len_per_gpu * base_cp + cp - 1) // cp
    rollout.log_prob_max_token_len_per_gpu = (rollout.log_prob_max_token_len_per_gpu * base_cp + cp - 1) // cp
    engine.tensor_model_parallel_size, engine.expert_model_parallel_size, engine.context_parallel_size = tp, ep, cp
    # The text dump contains no per-token vLLM routing decisions. Measure native Actor routing.
    engine.router_replay.drift_metric = engine.router_replay.pinew_piold_drift_enabled = False
    rollout.checkpoint_engine.backend = "naive"
    actor.optim.total_training_steps = (
        config.trainer.total_training_steps * config.trainer.v1.separate_async.parameter_sync_step
    )

    rank = 0
    if not args.check:
        if int(os.environ["WORLD_SIZE"]) != world or args.output_dir is None:
            parser.error(f"Launch with {world} GPU processes and an output directory")
        from verl.utils.distributed import initialize_global_process_group

        _, rank, _ = initialize_global_process_group()
    try:
        payload = [read_samples(args.rollouts, args.batch_size, config) if rank == 0 else None]
        if not args.check:
            dist.broadcast_object_list(payload, src=0, device=torch.device("cpu"))
        samples = payload[0]
        lengths = torch.tensor([len(prompt) + len(response) for prompt, response in samples])
        partitions = get_seqlen_balanced_partitions(calculate_workload(lengths).tolist(), dp, equal_size=True)
        info = dict(
            tp=tp,
            ep=ep,
            cp=cp,
            dp=dp,
            gpus=world,
            batch_size=len(samples),
            tokens=lengths.sum().item(),
            token_budget_per_gpu=actor.ppo_max_token_len_per_gpu,
            batch_sha256=hashlib.sha256(json.dumps(samples).encode()).hexdigest(),
        )
        if args.check:
            for partition in partitions:
                shard = make_batch(samples, partition)
                assert shard["input_ids"].values().numel() == lengths[partition].sum().item()
                positions = shard["position_ids"]
                assert positions.size(1) == 4 and torch.equal(positions.offsets(), shard["input_ids"].offsets())
        for mode in args.offload:
            selected = actor_with_offload(actor, mode)
            config.actor_rollout_ref.actor = selected
            overrides = selected.optim.override_optimizer_config
            case = dict(
                **info,
                experiment=args.experiment or str(args.config),
                offload_mode=mode,
                recompute_mode=args.recompute,
                recompute_granularity=selected.megatron.override_transformer_config.get("recompute_granularity"),
                recompute_method=selected.megatron.override_transformer_config.get("recompute_method"),
                recompute_num_layers=selected.megatron.override_transformer_config.get("recompute_num_layers"),
                param_offload=selected.megatron.param_offload,
                optimizer_offload=selected.megatron.optimizer_offload,
                optimizer_cpu_offload=overrides.get("optimizer_cpu_offload", False),
                optimizer_offload_fraction=overrides.get("optimizer_offload_fraction", 0.0),
                use_precision_aware_optimizer=selected.optim.use_precision_aware_optimizer,
            )
            if args.check:
                print("ACTOR_BENCH_CHECK " + json.dumps(case), flush=True)
            else:
                folder = args.output_dir if mode == "script" else args.output_dir / mode
                folder.mkdir(exist_ok=True, parents=True)
                result_path = folder / f"tp{tp}_ep{ep}_cp{cp}.json"
                try:
                    result = benchmark(config, args, samples, partitions, case)
                except torch.cuda.OutOfMemoryError as exc:
                    failure = dict(
                        **case,
                        status="CUDA_OOM",
                        rank=rank,
                        error=str(exc),
                        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                        peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                    )
                    result_path.with_suffix(f".oom.rank{rank}.json").write_text(json.dumps(failure, indent=2) + "\n")
                    print("ACTOR_BENCH_OOM " + json.dumps(failure), flush=True)
                    raise
                if result is not None:
                    result_path.write_text(json.dumps(result, indent=2) + "\n")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
