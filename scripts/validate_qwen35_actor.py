# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Run an Actor-only V1 smoke test on one eight-GPU node using a resolved experiment config."""

import argparse
import json
import math
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="Validate configuration without initializing Ray or CUDA.")
    args = parser.parse_args()

    from omegaconf import OmegaConf

    config = OmegaConf.load(args.config)
    actor = config.actor_rollout_ref.actor
    model = config.actor_rollout_ref.model
    engine = actor.megatron
    world_size = 8
    dp_size = world_size // (
        engine.tensor_model_parallel_size * engine.pipeline_model_parallel_size * engine.context_parallel_size
    )
    assert config.trainer.use_v1 and actor.strategy == "megatron"
    assert engine.tensor_model_parallel_size == engine.pipeline_model_parallel_size == 1
    assert engine.expert_model_parallel_size == 8 and engine.expert_tensor_parallel_size == 1
    assert engine.context_parallel_size == 4 and dp_size == 2
    assert engine.router_replay.mode == "disabled"
    assert not model.use_fused_kernels and not engine.use_dist_checkpointing
    assert Path(model.path, "config.json").is_file()
    assert actor.ppo_max_token_len_per_gpu * engine.context_parallel_size >= 20480
    assert config.data.max_prompt_length == 4096 and config.data.max_response_length == 16384
    # V1 normally fills this after constructing its dataloader; this probe has no trainer.
    actor.optim.total_training_steps = (
        config.trainer.total_training_steps * config.trainer.v1.separate_async.parameter_sync_step
    )
    print("Actor smoke config: TP1 CP4 EP8 ETP1 PP1 DP2; short=512, long=20480; 4 sequences per update", flush=True)
    if args.check:
        return

    import ray
    import torch

    from verl import DataProto
    from verl.single_controller.base.decorator import Dispatch, register
    from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
    from verl.utils import tensordict_utils as tu
    from verl.workers.engine_workers import ActorRolloutRefWorker
    from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

    class ProbeActor(ActorRolloutRefWorker):
        @register(dispatch_mode=Dispatch.ONE_TO_ALL)
        def memory_status(self, reset=False):
            torch.cuda.synchronize()
            if reset:
                torch.cuda.reset_peak_memory_stats()
            return {
                "rank": self.rank,
                "gpu": torch.cuda.get_device_name(),
                "allocated_gib": torch.cuda.memory_allocated() / 2**30,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {"config": str(args.config), "status": "running", "stages": []}

    def record(event, **fields):
        entry = {"event": event, "time": time.time(), **fields}
        results["stages"].append(entry)
        print(json.dumps(entry, default=str), flush=True)
        (args.output_dir / "result.json").write_text(json.dumps(results, indent=2, default=str) + "\n")

    def numbers(value):
        if isinstance(value, (list, tuple)):
            return [number for item in value for number in numbers(item)]
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().reshape(-1).tolist()
        return [float(value)]

    try:
        assert torch.cuda.device_count() == world_size, "This probe requires exactly eight visible GPUs"
        record("ray_start")
        ray.init(num_cpus=32, num_gpus=world_size, include_dashboard=False, log_to_driver=True)
        pool = RayResourcePool(process_on_nodes=[world_size], use_gpu=True)
        workers = RayWorkerGroup(
            resource_pool=pool,
            ray_cls_with_init=RayClassWithInitArgs(
                cls=ray.remote(ProbeActor), config=config.actor_rollout_ref, role="actor"
            ),
        )
        record("model_load_start")
        workers.init_model()
        record("model_loaded", memory=workers.memory_status())

        # Two sequences per DP rank exercise accumulation at the full-length token budget.
        # Synthetic tokens test execution and memory, not mathematical accuracy or convergence.
        batch_size = 2 * dp_size
        model_config = json.loads(Path(model.path, "config.json").read_text())
        vocab_size = model_config.get("text_config", model_config)["vocab_size"]
        for step, (prompt_length, response_length) in enumerate(((128, 384), (4096, 16384)), start=1):
            seq_length = prompt_length + response_length
            generator = torch.Generator().manual_seed(42 + step)
            input_ids = torch.randint(0, min(vocab_size, 100000), (batch_size, seq_length), generator=generator)
            data = DataProto.from_single_dict(
                {
                    "input_ids": input_ids,
                    "prompts": input_ids[:, :prompt_length],
                    "responses": input_ids[:, prompt_length:],
                    "attention_mask": torch.ones_like(input_ids),
                    "position_ids": torch.arange(seq_length).expand(batch_size, -1).clone(),
                    "response_mask": torch.ones((batch_size, response_length), dtype=torch.long),
                },
                meta_info={
                    "temperature": config.actor_rollout_ref.rollout.temperature,
                    "global_token_num": [seq_length] * batch_size,
                    "compute_loss": False,
                    "calculate_entropy": False,
                    "global_steps": step,
                },
            )
            workers.memory_status(reset=True)
            started = time.monotonic()
            record("logprob_start", step=step, sequence_length=seq_length, batch_size=batch_size)
            unpadded = left_right_2_no_padding(data.to_tensordict())
            output = workers.compute_log_prob(unpadded)
            old_log_probs = no_padding_2_padding(tu.get(output, "log_probs"), unpadded).cpu()
            assert torch.isfinite(old_log_probs).all(), "Non-finite log probabilities"
            record("logprob_complete", step=step, seconds=time.monotonic() - started)

            data.batch["old_log_probs"] = old_log_probs
            signs = torch.tensor([1.0, -1.0] * dp_size).unsqueeze(1)
            data.batch["advantages"] = signs.expand(batch_size, response_length).clone()
            batch = left_right_2_no_padding(data.to_tensordict())
            tu.assign_non_tensor(batch, global_batch_size=batch_size, mini_batch_size=batch_size, epochs=1, seed=42)
            record("update_start", step=step)
            output = workers.update_actor(batch)
            metrics = tu.get(output, "metrics")
            grad_norms = numbers(metrics["grad_norm"])
            assert grad_norms and all(math.isfinite(value) and value > 0 for value in grad_norms), grad_norms
            record(
                "update_complete",
                step=step,
                sequence_length=seq_length,
                total_seconds=time.monotonic() - started,
                grad_norm=grad_norms,
                memory=workers.memory_status(),
                metrics=metrics,
            )
        results["status"] = "passed"
        record("passed")
    except BaseException as error:
        results["status"] = "failed"
        record("failed", error=repr(error))
        raise
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
