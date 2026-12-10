"""Single-GPU ALFWorld evaluation using the existing agent loop and native vLLM.

Loads only inference weights. No trainer, optimizer, distributed actor, or Ray
cluster is created. Each game/sample/turn receives the same seed across variants.
"""

import argparse
import asyncio
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace


def request_seed(game_file, sample, turn, seed=42):
    value = f"{seed}:{game_file}:{sample}:{turn}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "little") % (2**31)


class LocalServer:
    def __init__(self, engine, game_file, sample, limiter):
        self.engine = engine
        self.game_file = game_file
        self.sample = sample
        self.turn = 0
        self._alfworld_env_limiter = limiter

    async def generate(self, request_id, prompt_ids, sampling_params, priority=0):
        from vllm import SamplingParams

        params = dict(sampling_params)
        params.pop("logprobs", None)
        params["seed"] = request_seed(self.game_file, self.sample, self.turn)
        self.turn += 1
        final = None
        async for output in self.engine.generate(
            prompt={"prompt_token_ids": prompt_ids},
            sampling_params=SamplingParams(**params),
            request_id=f"{request_id}-{self.turn}",
        ):
            final = output
        if final is None or not final.outputs:
            raise RuntimeError("vLLM returned no completion")
        return SimpleNamespace(
            token_ids=list(final.outputs[0].token_ids), log_probs=None, routed_experts=None, extra_fields={}
        )


async def evaluate(args):
    import pyarrow.parquet as pq
    import torch
    import vllm
    from omegaconf import OmegaConf
    from transformers import AutoTokenizer
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    from verl.experimental.agent_loop.agent_loop import DictConfigWrap
    from verl.experimental.agent_loop.alfworld_agent_loop import ALFWorldAgentLoop

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    model = (Path(args.models) / args.variant).resolve()
    rows = []
    for name in ("valid_seen", "valid_unseen"):
        rows.extend(pq.read_table(Path(args.data) / f"{name}.parquet").to_pylist())
    rows.sort(key=lambda row: row["extra_info"]["game_file"])
    if args.limit_games:
        rows = rows[: args.limit_games]
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    settings = dict(
        model=str(model),
        tokenizer=str(model),
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        seed=42,
        max_model_len=20480,
        gpu_memory_utilization=args.gpu_memory_utilization,
        kv_cache_memory_bytes=args.kv_cache_memory_bytes,
        max_num_seqs=args.concurrency,
        max_num_batched_tokens=4096,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        enforce_eager=True,
        disable_log_stats=True,
    )
    manifest = dict(
        variant=args.variant,
        engine=settings,
        samples_per_game=2,
        games=len(rows),
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        max_steps=50,
        max_action_tokens=128,
        max_prompt_length=4096,
        max_response_length=16384,
        seed_scheme="SHA256(global_seed=42, game_file, sample, turn); shared across variants",
        vllm_version=vllm.__version__,
        torch_version=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        agent_class="verl.experimental.agent_loop.alfworld_agent_loop.ALFWorldAgentLoop",
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"event": "loading_model", "variant": args.variant, "games": len(rows)}), flush=True)
    engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**settings))
    trainer_config = DictConfigWrap(
        config=OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "rollout": {"prompt_length": 4096, "response_length": 16384, "enable_rollout_routing_replay": False}
                }
            }
        )
    )
    data_config = DictConfigWrap(config=OmegaConf.create({"apply_chat_template_kwargs": {"enable_thinking": False}}))
    limiter = (args.concurrency, asyncio.Semaphore(args.concurrency))
    completed = []
    started = time.monotonic()

    async def episode(row, sample):
        info = row["extra_info"]
        server = LocalServer(engine, info["game_file"], sample, limiter)
        agent = ALFWorldAgentLoop(
            trainer_config=trainer_config,
            server_manager=server,
            tokenizer=tokenizer,
            processor=None,
            dataset_cls=None,
            data_config=data_config,
            hf_model_type="bailing_hybrid",
            max_steps=50,
            max_action_tokens=128,
            max_concurrent_envs=args.concurrency,
        )
        result = await agent.run(dict(temperature=0.6, top_p=0.95, top_k=-1, repetition_penalty=1.0), extra_info=info)
        record = dict(
            game_file=info["game_file"],
            split=info["split"],
            sample=sample,
            score=result.reward_score,
            steps=result.num_turns // 2,
            prompt_ids=result.prompt_ids,
            response_ids=result.response_ids,
            response_mask=result.response_mask,
        )
        # No await between writes: serialize complete records on the event loop.
        with (out / "episodes.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        completed.append(record)
        print(
            json.dumps(
                {
                    "event": "episode_complete",
                    "variant": args.variant,
                    "completed": len(completed),
                    "total": len(rows) * 2,
                    "score": result.reward_score,
                    "steps": result.num_turns // 2,
                    "elapsed_s": round(time.monotonic() - started, 1),
                }
            ),
            flush=True,
        )

    tasks = [asyncio.create_task(episode(row, sample)) for row in rows for sample in range(2)]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        engine.shutdown()
    summary = {}
    for name in ("valid_seen", "valid_unseen", "all"):
        selected = [r for r in completed if name == "all" or r["split"] == name]
        if selected:
            summary[name] = dict(
                episodes=len(selected),
                successes=sum(r["score"] for r in selected),
                success_rate=sum(r["score"] for r in selected) / len(selected),
                mean_steps=sum(r["steps"] for r in selected) / len(selected),
            )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "evaluation_complete", "variant": args.variant, "summary": summary}), flush=True)


def compare(args):
    import numpy as np

    root = Path(args.results)
    results = {}
    summaries = {}
    devices = {}
    common_settings = None
    for variant in ("B75_R75", "B75_R0", "B0_R0", "B0_R75"):
        if not (root / variant / "summary.json").exists():
            continue
        manifest = json.loads((root / variant / "manifest.json").read_text())
        manifest.pop("variant")
        # Physical CUDA ordinal is provenance, not an inference hyperparameter.
        # The GPU model, software and every engine/sampling setting must match.
        devices[variant] = manifest.pop("cuda_visible_devices")
        manifest["engine"] = {k: v for k, v in manifest["engine"].items() if k not in ("model", "tokenizer")}
        if common_settings is None:
            common_settings = manifest
        elif common_settings != manifest:
            raise ValueError("Evaluation settings differ across variants")
        rows = [json.loads(line) for line in (root / variant / "episodes.jsonl").open()]
        seen = set()
        for row in rows:
            key = (row["game_file"], row["sample"])
            if key in seen or row["sample"] not in (0, 1):
                raise ValueError("Duplicate or invalid paired sample")
            seen.add(key)
        results[variant] = rows
        summaries[variant] = json.loads((root / variant / "summary.json").read_text())
    comparisons = {}
    for before, after in (("B75_R75", "B75_R0"), ("B0_R0", "B0_R75")):
        if before not in results or after not in results:
            continue
        for split in ("valid_seen", "valid_unseen", "all"):

            def by_game(rows, split=split):
                d = defaultdict(list)
                for r in rows:
                    if split == "all" or r["split"] == split:
                        d[r["game_file"]].append(r["score"])
                return d

            a, b = by_game(results[before]), by_game(results[after])
            if a.keys() != b.keys() or any(len(a[k]) != 2 or len(b[k]) != 2 for k in a):
                raise ValueError("Incomplete paired game coverage")
            if not a:
                continue
            delta = np.array([np.mean(b[k]) - np.mean(a[k]) for k in sorted(a)])
            rng = np.random.default_rng(42)
            draws = rng.choice(delta, size=(10000, len(delta)), replace=True).mean(axis=1)
            comparisons[f"{after}_minus_{before}/{split}"] = dict(
                games=len(delta),
                success_rate_difference=float(delta.mean()),
                paired_game_bootstrap_95ci=np.quantile(draws, [0.025, 0.975]).tolist(),
            )
    report = dict(available_variants=list(results), devices=devices, summaries=summaries, comparisons=comparisons)
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("evaluate")
    p.add_argument("--variant", required=True, choices=["B75_R75", "B75_R0", "B0_R0", "B0_R75"])
    p.add_argument("--models", required=True)
    p.add_argument("--data", default="data/alfworld")
    p.add_argument("--output", required=True)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    p.add_argument("--kv-cache-memory-bytes", type=int, default=4 * 1024**3)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--limit-games", type=int, default=0)
    p.set_defaults(func=lambda args: asyncio.run(evaluate(args)))
    c = commands.add_parser("compare")
    c.add_argument("--results", required=True)
    c.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
