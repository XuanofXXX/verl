"""Evaluate MetaWorld+ privileged tasks against an existing vLLM /v1 service.

Reuses the prepared ME2B template; never starts a model, trains, or deletes that
shared template. Each trial owns and cleans up its agent/verifier sandboxes.
"""

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import os
import signal
import time
import traceback
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from examples.efe.tasks import make_row

REPO = Path(__file__).resolve().parents[2]


def atomic_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def select_tasks(source, names):
    root = source / "tasks/metaworldplus"
    if not names:
        tasks = sorted(root.glob("metaworldplus-*-privileged"))
        if len(tasks) != 50:
            raise ValueError(
                f"Expected all 50 privileged tasks, found {len(tasks)}. Download tasks/metaworldplus "
                "or explicitly select a subset with --task reach --task push."
            )
    else:
        tasks = []
        for name in names:
            name = name if name.startswith("metaworldplus-") else f"metaworldplus-{name}-i00-privileged"
            if Path(name).name != name or not name.endswith("-privileged"):
                raise ValueError(f"Invalid privileged task name: {name}")
            tasks.append(root / name)
        tasks = sorted(set(tasks))
    for task in tasks:
        if not (task / "task.toml").is_file():
            raise ValueError(f"Task assets missing: {task}")
    return tasks


def summarize(records, planned):
    graded = [row for row in records if row["status"] == "graded"]
    successes = sum(row["reward"] == 1 for row in graded)
    errors = sum(row["status"] == "error" for row in records)
    return dict(
        official_environment=False,
        planned=planned,
        graded=len(graded),
        successes=successes,
        task_failures=len(graded) - successes,
        errors=errors,
        pending=planned - len(records),
        coverage=len(graded) / planned,
        success_rate=successes / planned if len(graded) == planned else None,
        success_rate_graded=successes / len(graded) if graded else None,
        mean_wall_seconds=sum(row["wall_seconds"] for row in graded) / len(graded) if graded else None,
        assistant_tokens=sum(row["assistant_tokens"] for row in graded),
        tool_context_tokens=sum(row["tool_context_tokens"] for row in graded),
        results=records,
    )


def bind_run(output, specification, resume):
    path = output / "run.json"
    digest = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    if path.exists():
        if not resume:
            raise ValueError("Output already contains a run; use --resume or a new --output-dir")
        if json.loads(path.read_text())["fingerprint"] != digest:
            raise ValueError("Evaluation settings or task assets changed; choose a new --output-dir")
    else:
        atomic_json(path, dict(fingerprint=digest, specification=specification, created_at=time.time()))


def read_results(output, rows):
    return [
        json.loads(path.read_text())
        for row in rows
        if (path := output / Path(row["extra_info"]["task_dir"]).name / "result.json").exists()
    ]


async def run_trials(rows, output, concurrency, evaluate_one, retry_errors=False):
    slots = asyncio.Semaphore(concurrency)

    async def one(row):
        name = Path(row["extra_info"]["task_dir"]).name
        task_output = output / name
        target = task_output / "result.json"
        if target.exists():
            previous = json.loads(target.read_text())
            if previous["status"] == "graded" or not retry_errors:
                return
        async with slots:
            # A failed cleanup must not silently launch a second concurrent attempt.
            for path in task_output.glob("attempts/*/trials/*/environment.json"):
                state = json.loads(path.read_text())
                if any(state.get(role + "_id") and not state.get(role + "_deleted") for role in ("agent", "verifier")):
                    raise RuntimeError(f"Previous sandbox cleanup incomplete; inspect {path}")
            attempt = task_output / "attempts" / uuid4().hex
            attempt.mkdir(parents=True)
            started = time.monotonic()
            result = dict(task=name, task_sha256=row["extra_info"]["task_sha256"], attempt_dir=str(attempt))
            print(f"START {name}", flush=True)
            try:
                result.update(await evaluate_one(row, attempt), status="graded")
            except asyncio.CancelledError:
                result.update(status="error", error_type="CancelledError", detail="Evaluation interrupted")
                raise
            except Exception as exc:
                # Keep runtime/API/grader errors separate from a scored task failure.
                result.update(status="error", error_type=type(exc).__name__, detail=str(exc))
                (attempt / "error.log").write_text(traceback.format_exc())
            finally:
                result["wall_seconds"] = round(time.monotonic() - started, 3)
                atomic_json(attempt / "result.json", result)
                atomic_json(target, result)
                atomic_json(output / "summary.json", summarize(read_results(output, rows), len(rows)))
            print(f"{result['status'].upper()} {name} reward={result.get('reward')}", flush=True)

    tasks = [asyncio.create_task(one(row)) for row in rows]
    group = asyncio.gather(*tasks)
    try:
        # Cancel children once below. A cancelled gather would cancel them first,
        # and a second cancel could interrupt their sandbox cleanup.
        await asyncio.shield(group)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()

        async def settle():
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.gather(group, return_exceptions=True)
            atomic_json(output / "summary.json", summarize(read_results(output, rows), len(rows)))

        cleanup = asyncio.create_task(settle())
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
            raise


async def evaluate(args, rows, sandbox, settings):
    import httpx
    from omegaconf import OmegaConf
    from transformers import AutoConfig, AutoTokenizer

    from examples.efe.agent_loop import EFEAgentLoop
    from examples.efe.smoke import CompletionServer
    from verl.experimental.agent_loop.agent_loop import DictConfigWrap

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model_type = AutoConfig.from_pretrained(args.model_path, local_files_only=True).model_type
    headers = {}
    if key := os.environ.get(args.api_key_env):
        headers["Authorization"] = "Bearer " + key
    async with httpx.AsyncClient(timeout=args.request_timeout, trust_env=False, headers=headers) as client:
        response = await client.get(args.base_url + "/models")
        response.raise_for_status()
        models = response.json()["data"]
        if args.model is None:
            if len(models) != 1:
                raise ValueError("vLLM serves multiple models; specify --model")
            args.model = models[0]["id"]
        selected = next((model for model in models if model["id"] == args.model), None)
        if selected is None:
            raise ValueError(f"Model {args.model!r} is not served by {args.base_url}")
        if (selected.get("max_model_len") or math.inf) < args.prompt_tokens + args.response_tokens:
            raise ValueError("Server context is too short; lower --prompt-tokens / --response-tokens")
        settings["model"] = args.model
        bind_run(args.output_dir, settings, args.resume)
        server = CompletionServer(client, args.base_url, args.model, tokenizer.eos_token_id)
        config = OmegaConf.create(
            {
                "actor_rollout_ref": {
                    "rollout": {
                        "prompt_length": args.prompt_tokens,
                        "response_length": args.response_tokens,
                        "multi_turn": {"format": args.tool_format},
                    }
                }
            }
        )

        async def one(row, attempt):
            agent = EFEAgentLoop(
                trainer_config=DictConfigWrap(config=config),
                server_manager=server,
                tokenizer=tokenizer,
                processor=None,
                dataset_cls=None,
                hf_model_type=model_type,
                data_config=DictConfigWrap(
                    config=OmegaConf.create(
                        {
                            "apply_chat_template_kwargs": {"enable_thinking": args.thinking},
                        }
                    )
                ),
                sandbox=sandbox | {"log_dir": str(attempt / "trials")},
                max_turns=args.max_turns,
                max_concurrent=args.concurrency,
            )
            result = await agent.run(
                {
                    "temperature": args.temperature,
                    "seed": args.sampling_seed,
                    "logprobs": True,
                    "max_tokens": args.max_tokens,
                },
                raw_prompt=row["prompt"],
                extra_info=row["extra_info"],
                uid=Path(row["extra_info"]["task_dir"]).name,
            )
            if result.reward_score not in (0, 1):
                raise ValueError("Expected binary EFE success reward")
            (attempt / "agent_output.json").write_text(result.model_dump_json(indent=2))
            grade = json.loads((Path(result.extra_fields["efe_trial_dir"]) / "reward.json").read_text())
            return dict(
                reward=result.reward_score,
                prompt_tokens=len(result.prompt_ids),
                response_tokens=len(result.response_ids),
                assistant_tokens=sum(result.response_mask),
                tool_context_tokens=result.response_mask.count(0),
                n_actions=grade.get("n_actions"),
                **result.extra_fields,
            )

        current = asyncio.current_task()
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGTERM, current.cancel)
        try:
            await run_trials(rows, args.output_dir, args.concurrency, one, args.retry_errors)
        finally:
            loop.remove_signal_handler(signal.SIGTERM)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    cli.add_argument("--model", help="Served model name; auto-detected if /models contains exactly one")
    cli.add_argument("--model-path", type=Path, help="Local tokenizer and HF config matching the served model")
    cli.add_argument("--api-key-env", default="VLLM_API_KEY", help="Optional inference API key environment variable")
    cli.add_argument("--source-dir", type=Path, default=REPO / "data/efe/source")
    cli.add_argument("--manifest", type=Path, default=REPO / "output/efe/prepared/manifest.json")
    cli.add_argument("--output-dir", type=Path, default=REPO / "output/efe/eval")
    cli.add_argument("--task", action="append", help="Subset, e.g. --task reach --task push; default: all 50")
    cli.add_argument("--concurrency", type=int, default=2)
    cli.add_argument("--max-turns", type=int, default=16)
    cli.add_argument("--prompt-tokens", type=int, default=8192)
    cli.add_argument("--response-tokens", type=int, default=16384, help="Cumulative response, including tool context")
    cli.add_argument("--max-tokens", type=int, default=4096, help="Maximum generation tokens per model call")
    cli.add_argument("--request-timeout", type=float, default=600)
    cli.add_argument("--episode-timeout", type=float, default=1800)
    cli.add_argument("--temperature", type=float, default=0)
    cli.add_argument("--sampling-seed", type=int, default=42, help="Model sampling seed; does not change frozen scenes")
    cli.add_argument("--tool-format", choices=["qwen3_coder", "hermes"], default="qwen3_coder")
    cli.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument(
        "--retry-errors", action="store_true", help="With --resume, retry errors; never retry graded failures"
    )
    cli.add_argument("--list-tasks", action="store_true")
    cli.add_argument("--dry-run", action="store_true", help="Validate assets/config; no network or sandboxes")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    args.source_dir, args.output_dir = args.source_dir.resolve(), args.output_dir.resolve()
    tasks = select_tasks(args.source_dir, args.task)
    if args.list_tasks:
        print("\n".join(task.name for task in tasks))
        return 0
    if not args.model_path or not args.model_path.is_dir():
        cli.error("--model-path must be an existing local model/tokenizer directory")
    args.model_path = args.model_path.resolve()
    args.base_url = args.base_url.rstrip("/")
    url = urlsplit(args.base_url)
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username
        or url.password
        or url.query
        or url.fragment
    ):
        cli.error("--base-url must be an HTTP(S) API base without embedded credentials/query/fragment")
    if args.retry_errors and not args.resume:
        cli.error("--retry-errors requires --resume")
    positive = [
        args.concurrency,
        args.max_turns,
        args.prompt_tokens,
        args.response_tokens,
        args.max_tokens,
        args.request_timeout,
        args.episode_timeout,
    ]
    if any(not math.isfinite(value) or value <= 0 for value in positive):
        cli.error("Concurrency, budgets and timeouts must be finite and positive")
    if not math.isfinite(args.temperature) or not 0 <= args.temperature <= 2:
        cli.error("--temperature must be in [0, 2]")
    manifest = json.loads(args.manifest.read_text())
    sandbox = dict(manifest["sandbox"], source_dir=str(args.source_dir), episode_timeout=args.episode_timeout)
    if sandbox["setup_timeout"] + sandbox["episode_timeout"] + sandbox["verifier_timeout"] > 3300:
        cli.error("Combined sandbox setup/episode/verifier budgets exceed 3300 seconds")
    for name in ("python", "api_key_file"):
        if not Path(sandbox[name]).is_file():
            cli.error(f"Prepared sandbox {name} is missing; rerun examples.efe.prepare")
    rows = [make_row(task, args.source_dir, sandbox["template"]) for task in tasks]
    settings = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
        if name not in {"resume", "retry_errors", "dry_run", "list_tasks", "output_dir", "manifest"}
    }
    settings.update(
        rows=rows,
        sandbox={key: value for key, value in sandbox.items() if key != "log_dir"},
        image_build=manifest["image_build"],
        official_environment=False,
        scene_seeds="task-defaults",
    )
    if args.dry_run:
        print(
            json.dumps(
                dict(
                    tasks=len(rows),
                    names=[task.name for task in tasks],
                    template=sandbox["template"],
                    base_url=args.base_url,
                    output=str(args.output_dir),
                ),
                indent=2,
            )
        )
        return 0
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            cli.error("Another evaluator is using this output directory")
        asyncio.run(evaluate(args, rows, sandbox, settings))
    summary = json.loads((args.output_dir / "summary.json").read_text())
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}, indent=2))
    print(f"Results: {args.output_dir / 'summary.json'}")
    return 0 if summary["graded"] == summary["planned"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
