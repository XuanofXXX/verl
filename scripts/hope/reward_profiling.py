"""Sample a single-turn training set with local or remote vLLM servers and rank prompts by empirical accuracy."""

import argparse
import asyncio
import contextlib
import fcntl
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import uuid
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import aiohttp
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def absolute_path(value):
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise argparse.ArgumentTypeError(f"expected an absolute path, got {value!r}")
    return path.resolve()


def parse_args():
    output_root = Path(__file__).resolve().parents[2] / "output" / "reward_profiling"
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="Reuse --output-dir with the same model and sampling settings to resume. "
        "CodeContests executes generated Python locally. Run it on an isolated evaluation node.",
    )
    parser.add_argument("task", choices=["math", "codecontests"], help=argparse.SUPPRESS)
    parser.add_argument(
        "model",
        nargs="?",
        type=absolute_path,
        default=os.getenv("MODEL_PATH"),
        help="Hugging Face model path or MODEL_PATH",
    )
    parser.add_argument("--data", type=absolute_path, default=os.getenv("TRAIN_DATA_PATH"), help="training Parquet")
    parser.add_argument(
        "--output-dir",
        type=absolute_path,
        default=os.getenv("PROFILE_OUTPUT_DIR"),
        help=f"output directory (otherwise {output_root}/<task>_<timestamp>)",
    )
    parser.add_argument(
        "--samples", type=positive, default=os.getenv("ROLLOUT_N", "16"), help="maximum answers per prompt"
    )
    parser.add_argument(
        "--initial-samples",
        type=positive,
        default=os.getenv("PROFILE_INITIAL_SAMPLES"),
        help="only extend perfect prompts from this many attempts to --samples",
    )
    parser.add_argument("--limit", type=positive, help="only profile the first N rows")
    parser.add_argument(
        "--concurrency",
        type=positive,
        default=os.getenv("PROFILE_CONCURRENCY", "16"),
        help="concurrent prompts per server",
    )
    parser.add_argument("--tp", type=positive, default=os.getenv("ROLLOUT_TP", "4"), help="tensor parallel size")
    parser.add_argument("--dp", type=positive, default=os.getenv("ROLLOUT_DP", "2"), help="local data parallel size")
    parser.add_argument("--ep", default=os.getenv("ROLLOUT_EP", "auto"), help="auto, 1, or TP * DP for MoE")
    parser.add_argument(
        "--base-url", default=os.getenv("PROFILE_BASE_URL"), help="comma-separated vLLM server URLs (optional /v1)"
    )
    parser.add_argument("--served-model", default=os.getenv("PROFILE_SERVED_MODEL"), help="remote model ID")
    parser.add_argument("--port", type=positive, default=8000, help="local vLLM port")
    parser.add_argument(
        "--max-tokens", type=positive, default=os.getenv("MAX_RESPONSE_LENGTH", "16384"), help="response token budget"
    )
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
    parser.add_argument("--top-p", type=float, default=1.0, help="nucleus sampling probability")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True, help="Qwen thinking mode")
    args = parser.parse_args()
    if not args.model or not args.data:
        parser.error("provide a model path and a dataset")
    if not (0 < args.temperature <= 2 and 0 < args.top_p <= 1):
        parser.error("expected 0 < temperature <= 2 and 0 < top-p <= 1")
    args.initial_samples = args.initial_samples or args.samples
    if args.initial_samples > args.samples:
        parser.error("--initial-samples cannot exceed --samples")
    if args.base_url:
        urls = [url.strip().rstrip("/").removesuffix("/v1") for url in args.base_url.split(",")]
        if not all(url.startswith(("http://", "https://")) for url in urls) or len(set(urls)) != len(urls):
            parser.error("--base-url requires distinct HTTP(S) server URLs")
        args.base_url = ",".join(urls)
        args.served_model = args.served_model or args.model.name
    args.model = str(args.model)
    if not args.output_dir:
        args.output_dir = output_root / f"{args.task}_{datetime.now():%Y%m%d_%H%M%S}"
    return args


def expert_parallel_size(args):
    # Qwen3.5 stores the expert count inside text_config. Other HF models use the root.
    if args.ep == "auto":
        config = json.loads((Path(args.model) / "config.json").read_text())
        text = config.get("text_config") or config
        keys = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
        moe = "moe" in text.get("model_type", "").lower()
        for key in keys:
            count = text.get(key) or 0
            if isinstance(count, list):
                count = max(count, default=0)
            moe |= count > 1
        return args.tp * args.dp if moe else 1
    ep = int(args.ep)
    if ep not in (1, args.tp * args.dp):
        raise ValueError(f"EP must be 1 or TP * DP = {args.tp * args.dp}, got {ep}")
    return ep


def server_command(args, name):
    ep = expert_parallel_size(args)
    # Match the token budget in qwen3_30a3b_template.sh.
    prompt_length = positive(os.getenv("MAX_PROMPT_LENGTH", "4096"))
    micro_batch = positive(os.getenv("LOG_PROB_MICRO_BATCH_SIZE_PER_GPU", "1"))
    batched_tokens = (prompt_length + args.max_tokens) * micro_batch
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        args.model,
        "--served-model-name",
        name,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--tensor-parallel-size",
        str(args.tp),
        "--data-parallel-size",
        str(args.dp),
        "--data-parallel-size-local",
        str(args.dp),
        "--distributed-executor-backend",
        "mp",
        "--dtype",
        "bfloat16",
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--disable-custom-all-reduce",
        "--max-num-seqs",
        os.getenv("ROLLOUT_MAX_NUM_SEQS", "384"),
        "--max-num-batched-tokens",
        str(batched_tokens),
        "--scheduling-policy",
        os.getenv("ROLLOUT_SCHEDULING_POLICY", "priority"),
        "--compilation-config",
        '{"cudagraph_mode":"FULL_AND_PIECEWISE"}',
        "--generation-config",
        "vllm",
        "--gpu-memory-utilization",
        os.getenv("ROLLOUT_GPU_MEM_UTIL", "0.9"),
        "--language-model-only",
    ]
    if ep > 1:
        cmd.append("--enable-expert-parallel")
    return cmd


@contextlib.asynccontextmanager
async def serve(args, session):
    if args.base_url:
        async with session.get("/v1/models", timeout=aiohttp.ClientTimeout(total=30)) as response:
            response.raise_for_status()
            models = {m["id"]: m for m in (await response.json())["data"]}
        if args.served_model not in models:
            raise ValueError(f"Expected {args.served_model}, available models: {list(models)}")
        info = models[args.served_model]
        print(f"Using {args.base_url}, model={args.served_model}, max_model_len={info.get('max_model_len')}")
        yield args.served_model
        return

    name = f"profile-{uuid.uuid4().hex}"
    log = args.output_dir / "vllm.log"
    cmd = server_command(args, name)
    ep = args.tp * args.dp if "--enable-expert-parallel" in cmd else 1
    print(f"Starting vLLM (TP={args.tp}, DP={args.dp}, EP={ep}, prefix caching enabled), log: {log}")
    with log.open("a") as stream:
        print(shlex.join(cmd), file=stream, flush=True)
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited with {proc.returncode}, see {log}")
            try:
                async with session.get("/v1/models", timeout=aiohttp.ClientTimeout(total=5)) as response:
                    if response.ok:
                        models = (await response.json())["data"]
                        if not any(model["id"] == name for model in models):
                            raise RuntimeError(f"Port {args.port} already serves another model, choose --port")
                        break
            except (aiohttp.ClientConnectionError, TimeoutError):
                pass
            await asyncio.sleep(2)
        else:
            raise TimeoutError(f"vLLM startup timed out, see {log}")
        yield name
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


CODE_FAILURES = ("no_final_code", "timeout", "runtime_error", "other_failure")


def failure_types(task):
    return ("wrong_answer", *CODE_FAILURES) if task == "codecontests" else ("wrong_answer",)


def judge(task, row, answer):
    truth = row["reward_model"]["ground_truth"]
    if task == "math":
        from verl.utils.reward_score.math_dapo import compute_score

        result = compute_score(answer, truth)
    else:
        from examples.codecontests.local_reward import compute_score

        result = compute_score(row["data_source"], answer, truth, row.get("extra_info"))
    if result["acc"]:
        return "passed"
    if task == "math":
        return "wrong_answer"
    # Count the first failing test once per answer, following the local judge.
    reason = result["failure_reason"]
    if reason == "output_limit":
        return "runtime_error"
    return reason if reason in failure_types(task) else "other_failure"


def completion_text(choice):
    # The training judge sees the full decoded sequence, including unfinished reasoning.
    message = choice["message"]
    content = message.get("content")
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if choice["finish_reason"] not in ("stop", "length"):
        raise ValueError(f"Invalid vLLM finish reason: {choice['finish_reason']}")
    if reasoning and isinstance(reasoning, str):
        return reasoning + ("</think>" + content if content else "")
    if not isinstance(content, str):
        raise aiohttp.ClientPayloadError("Missing vLLM completion text")
    return content


async def request_completions(session, payload):
    for attempt in range(5):
        try:
            async with session.post("/v1/chat/completions", json=payload) as response:
                if response.ok:
                    data = await response.json()
                    choices = data["choices"]
                    if len(choices) != payload["n"]:
                        raise aiohttp.ClientPayloadError(f"Expected {payload['n']} answers, got {len(choices)}")
                    # Validate inside the retry loop so missing text can also trigger endpoint failover.
                    return data, [completion_text(choice) for choice in choices]
                error = f"vLLM HTTP {response.status}: {(await response.text())[:1000]}"
                if response.status not in (408, 429, 500, 502, 503, 504):
                    raise RuntimeError(error)
                raise aiohttp.ClientConnectionError(error)
        except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, TimeoutError) as exc:
            if attempt == 4:
                raise
            delay = 2 ** (attempt + 1)
            print(f"Request failed ({exc}), retrying in {delay}s")
            await asyncio.sleep(delay)


async def sample(session, model, args, row, n):
    payload = {
        "model": model,
        "messages": row["prompt"],
        "n": n,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "chat_template_kwargs": {"enable_thinking": args.thinking},
    }
    if args.base_url:
        # A pre-existing server may inherit top_k and penalties from the HF model defaults.
        payload.update(top_k=-1, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0)
    response_data, answers = await request_completions(session, payload)
    choices = response_data["choices"]
    # vLLM sums generated tokens over all choices, including thinking tokens.
    tokens = response_data["usage"]["completion_tokens"]
    outcomes = Counter(await asyncio.gather(*(asyncio.to_thread(judge, args.task, row, answer) for answer in answers)))
    stats = {
        "passed": outcomes["passed"],
        "samples": n,
        "pass_rate": outcomes["passed"] / n,
        "mean_response_length": tokens / n,
        # Truncation is independent of the judge verdict and can overlap any outcome.
        "truncated_count": sum(choice["finish_reason"] == "length" for choice in choices),
        **{f"{reason}_count": outcomes[reason] for reason in failure_types(args.task)},
    }
    if args.base_url and args.task == "math":
        # Diagnose split reasoning responses without storing generated text.
        stats["nonempty_content_count"] = sum(bool((c["message"].get("content") or "").strip()) for c in choices)
        stats["boxed_tail_count"] = sum(r"\boxed{" in answer[-300:] for answer in answers)
    return stats


def merge_samples(first, extra):
    n = first["samples"] + extra["samples"]
    passed = first["passed"] + extra["passed"]
    return {
        "passed": passed,
        "samples": n,
        "pass_rate": passed / n,
        "mean_response_length": sum(r["mean_response_length"] * r["samples"] for r in (first, extra)) / n,
        **{key: first[key] + extra[key] for key in first if key.endswith("_count")},
    }


def restore(args, size, journal):
    with args.data.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    config = {
        key: vars(args)[key] for key in ("task", "model", "samples", "max_tokens", "temperature", "top_p", "thinking")
    }
    config.update(data=str(args.data.resolve()), sha256=digest, rows=size)
    if args.initial_samples < args.samples:
        config["initial_samples"] = args.initial_samples
    manifest = args.output_dir / "config.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != config:
            raise ValueError("Profile configuration changed. Choose another --output-dir")
    else:
        if journal.stat().st_size:
            raise ValueError("Missing config.json for existing profile")
        manifest.write_text(json.dumps(config, indent=2) + "\n")
    return read_records(args, size, journal)


def read_journal(size, journal):
    records = {}
    with journal.open("rb+") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            record = json.loads(line)
            index = record["row"]
            if type(index) is not int or index in records or not 0 <= index < size:
                raise ValueError(f"Invalid result in {journal}: {record}")
            records[index] = record
    return records


def read_records(args, size, journal, *, first_round=False):
    records = read_journal(size, journal)
    for record in records.values():
        passed, n = record["passed"], record["samples"]
        if (
            type(n) is not int
            or type(passed) is not int
            or n not in (args.initial_samples, args.samples)
            or not 0 <= passed <= n
            or record["pass_rate"] != passed / n
            or first_round != (n < args.samples and passed == n)
        ):
            raise ValueError(f"Invalid result in {journal}: {record}")
    return records


def read_quarantine(output, size, records):
    path = output / "checker_errors.jsonl"
    excluded = read_journal(size, path) if path.exists() else {}
    for index, record in excluded.items():
        if index in records or not record.get("error"):
            raise ValueError(f"Invalid quarantine entry in {path}: {record}")
    return excluded


async def profile(args, table, records, journal):
    from examples.bytedance_codecontests.checker import CheckerError

    # Keep results.jsonl final-only. A crash during confirmation must not discard the first round.
    candidates = args.output_dir / "first_round_perfect.jsonl"
    candidates.touch(exist_ok=True)
    first_round = read_records(args, len(table), candidates, first_round=True)
    # All workers run on one event loop. A row is removed before any await and
    # remains assigned to that endpoint through confirmation unless the server fails.
    excluded = read_quarantine(args.output_dir, len(table), records)
    pending = deque(i for i in range(len(table)) if i not in records and i not in excluded)
    if not pending:
        return
    timeout = aiohttp.ClientTimeout(total=7200)
    urls = args.base_url.split(",") if args.base_url else [None]
    disabled = set()
    async with contextlib.AsyncExitStack() as stack:
        endpoints = []
        for url in urls:
            options = argparse.Namespace(**{**vars(args), "base_url": url})
            session = await stack.enter_async_context(
                aiohttp.ClientSession(url or f"http://127.0.0.1:{args.port}", timeout=timeout, trust_env=False)
            )
            try:
                model = await stack.enter_async_context(serve(options, session))
            except (aiohttp.ClientConnectionError, TimeoutError) as exc:
                if len(urls) == 1:
                    raise
                print(f"Skipping unavailable server {url}: {exc}")
                continue
            endpoints.append((url, session, model))

        with (
            journal.open("a", buffering=1) as log,
            candidates.open("a", buffering=1) as checkpoint,
            tqdm(total=len(table), initial=len(records) + len(excluded), unit="prompt") as progress,
        ):

            async def worker(url, session, model):
                while pending and url not in disabled:
                    i = pending.popleft()
                    try:
                        row = table.slice(i, 1).to_pylist()[0]
                        stats = first_round.get(i)
                        if stats is None:
                            stats = await sample(session, model, args, row, args.initial_samples)
                            if stats["passed"] == args.initial_samples < args.samples:
                                first_round[i] = {"row": i, **stats, "endpoint": url}
                                checkpoint.write(json.dumps(first_round[i]) + "\n")
                        if stats["passed"] == args.initial_samples < args.samples:
                            extra = await sample(session, model, args, row, args.samples - args.initial_samples)
                            stats = merge_samples(stats, extra)
                            if first_round[i].get("endpoint") != url:
                                stats["initial_endpoint"] = first_round[i].get("endpoint")
                    except CheckerError as exc:
                        info = row.get("extra_info") or {}
                        entry = {"row": i, "index": info.get("index"), "name": info.get("name"), "error": str(exc)}
                        with (args.output_dir / "checker_errors.jsonl").open("a") as errors:
                            errors.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        print(f"Quarantined input row {i}: {exc}", flush=True)
                        progress.update()
                        continue
                    except (aiohttp.ClientConnectionError, aiohttp.ClientPayloadError, TimeoutError) as exc:
                        if url not in disabled:
                            print(f"Disabling {url} after retries: {exc}")
                            disabled.add(url)
                        pending.appendleft(i)
                        return
                    except Exception as exc:
                        raise RuntimeError(
                            f"Failed on input row {i} at {url}. Resume with --output-dir {args.output_dir}"
                        ) from exc
                    records[i] = {"row": i, **stats}
                    if url:
                        records[i]["endpoint"] = url
                    log.write(json.dumps(records[i]) + "\n")
                    progress.update()

            # If the last in-flight row fails after other workers have exited,
            # start another pass on the surviving endpoints.
            while pending:
                active = [endpoint for endpoint in endpoints if endpoint[0] not in disabled]
                if not active:
                    raise RuntimeError(f"No available servers. Resume with --output-dir {args.output_dir}")
                async with asyncio.TaskGroup() as group:
                    for _ in range(min(args.concurrency, len(pending))):
                        for endpoint in active:
                            group.create_task(worker(*endpoint))


def export_results(table, records, n, output, task):
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    excluded = read_quarantine(output, len(table), records)
    if records.keys() | excluded.keys() != set(range(len(table))):
        raise ValueError("Cannot export until every input row has a score or a checker error")
    attempts = Counter(r.get("samples", n) for r in records.values())
    rates = {i: record["pass_rate"] for i, record in records.items()}
    kept = sorted((i for i in rates if rates[i] < 1), key=lambda i: (-rates[i], i))
    perfect = len(records) - len(kept)
    # Drop stale Hugging Face feature metadata when extending the training schema.
    ranked = table.take(pa.array(kept, type=pa.int64())).replace_schema_metadata(None)
    count_fields = ["truncated_count", *(f"{reason}_count" for reason in failure_types(task))]
    # Old journals have only pass rates. Preserve their rows with null diagnostics.
    for name in ("passed", "samples", "pass_rate", "mean_response_length", *count_fields):
        if name in ranked.column_names:
            ranked = ranked.drop([name])
        dtype = pa.int64() if name in ("passed", "samples", *count_fields) else pa.float64()
        values = [records[i].get(name, n if name == "samples" else None) for i in kept]
        ranked = ranked.append_column(name, pa.array(values, type=dtype))
    tmp = output / "train.parquet.tmp"
    pq.write_table(ranked, tmp)
    tmp.replace(output / "train.parquet")

    hist = Counter(rates[i] for i in kept)
    bins = sorted({k / total for total in set(attempts) | {n} for k in range(total)})
    # Include perfect prompts and weight each answer equally, even with different sample counts.
    measured = [record for record in records.values() if "mean_response_length" in record]
    measured_answers = sum(r.get("samples", n) for r in measured)
    diagnostics = {
        "prompts": len(measured),
        "answers": measured_answers,
        "mean_response_length": sum(r["mean_response_length"] * r.get("samples", n) for r in measured)
        / measured_answers
        if measured_answers
        else None,
        **{field: sum(r[field] for r in measured) if measured else None for field in count_fields},
    }
    summary = {
        "diagnostics_before_filtering": diagnostics,
        "total": len(table),
        "removed_perfect": perfect,
        "excluded_checker_errors": len(excluded),
        "kept": len(kept),
        "samples_per_prompt": next(iter(attempts)) if len(attempts) == 1 else None,
        "prompts_by_sample_count": dict(sorted(attempts.items())),
        "total_answers": sum(k * v for k, v in attempts.items()),
        "histogram": [{"pass_rate": rate, "prompts": hist[rate]} for rate in bins],
    }
    fig = Figure(figsize=(12, 5), layout="constrained")
    ax = fig.subplots()
    ticks = [*bins, 1.0]
    width = min(b - a for a, b in zip(ticks, ticks[1:], strict=False))
    bars = ax.bar(bins, [hist[rate] for rate in bins], width=0.85 * width, color="#167d87")
    if len(bins) <= 24:
        ax.bar_label(bars, padding=3)
        ax.set_xticks(
            ticks,
            [f"{100 * rate:.2f}".rstrip("0").rstrip(".") + "%" for rate in ticks],
            rotation=30 if n > 16 else 0,
        )
    else:
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set(
        xlim=(-0.5 / n, 1.02),
        xlabel="Pass rate (correct answers / actual attempts per prompt)",
        ylabel="Number of prompts",
        title=f"{len(kept):,} prompts retained    |    {perfect:,} perfect prompts removed"
        + (f"    |    {len(excluded):,} checker errors excluded" if excluded else ""),
    )
    ax.set_ylim(0, max(1, max(hist.values(), default=0) * 1.15))
    fig.savefig(output / "pass_rate_histogram.png", dpi=160)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Kept {len(kept)}/{len(table)} prompts. Ranked data and histogram: {output}")


def main():
    args = parse_args()
    # run_afo defaults to two workers. Only one node owns this local server and its output.
    if os.getenv("AFO_ENV_CLUSTER_SPEC") and int(json.loads(os.environ["AFO_ENV_CLUSTER_SPEC"])["index"]) != 0:
        print("Skipping nonzero AFO worker. Submit profiling with --num-workers 1.")
        return
    source = pq.ParquetFile(args.data)
    if args.limit and args.limit < source.metadata.num_rows:
        table = pa.Table.from_batches([next(source.iter_batches(batch_size=args.limit))])
    else:
        table = source.read()
    if not len(table) or not {"prompt", "reward_model", "data_source"} <= set(table.column_names):
        raise ValueError("Expected nonempty training data with prompt, reward_model and data_source")
    if args.data.resolve() == (args.output_dir / "train.parquet").resolve():
        raise ValueError("Output would overwrite the input dataset")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    journal = args.output_dir / "results.jsonl"
    with journal.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = restore(args, len(table), journal)
        print(
            f"{args.task}: {len(table)} prompts, initial={args.initial_samples}, maximum={args.samples} samples, "
            f"{len(records)} already complete. Model: {args.model}, "
            f"concurrency per server={args.concurrency}. Output: {args.output_dir}"
        )
        if len(records) < len(table):
            signal.signal(signal.SIGTERM, signal.default_int_handler)
            asyncio.run(profile(args, table, records, journal))
        export_results(table, records, args.samples, args.output_dir, args.task)


if __name__ == "__main__":
    main()
