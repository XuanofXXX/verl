"""Single-node Qwen3.5 vLLM comparison with real weights and fixed-length math continuations."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from time import perf_counter


def emit(folder, record):
    line = json.dumps(record, sort_keys=True)
    print("BENCH", line, flush=True)
    with (folder / "results.jsonl").open("a") as out:
        out.write(line + "\n")


def prompts(path, model, count, length):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    rows = []
    # Do not repeat a long context just to fill a batch: it would favor prefix caching.
    sources = [path] if path.is_file() else sorted(path.glob("*.jsonl"))
    seen = set()
    for source in sources:
        with source.open() as f:
            for line in f:
                sample = json.loads(line)
                ids = tokenizer.encode(sample["input"] + sample["output"], add_special_tokens=False)
                key = tuple(ids[:length])
                if len(key) == length and key not in seen:
                    seen.add(key)
                    rows.append(list(key))
                    if len(rows) == count:
                        return rows
    raise ValueError(f"Only {len(rows)} distinct contexts of length {length} in {path}")


async def wave(engine, dp, inputs, output_len, tag):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    events = []
    first = []
    done = []

    async def one(i, ids):
        params = SamplingParams(
            temperature=1.0,
            seed=42 + i,
            max_tokens=output_len,
            ignore_eos=True,
            logprobs=0,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        )
        tokens = 0
        async for result in engine.generate({"prompt_token_ids": ids}, params, f"{tag}-{i}", data_parallel_rank=i % dp):
            now = perf_counter()
            n = len(result.outputs[0].token_ids)
            if n:
                if tokens == 0:
                    first.append(now)
                tokens += n
                events.append((now, n))
        if tokens != output_len:
            raise RuntimeError(f"request {i} returned {tokens}/{output_len} tokens")
        done.append(perf_counter())

    start = perf_counter()
    await asyncio.gather(*(one(i, ids) for i, ids in enumerate(inputs)))
    elapsed = perf_counter() - start
    total = len(inputs) * output_len
    # Only count a common decode interval if all requests were active together.
    lo, hi = max(first), min(done)
    active = sum(n for t, n in events if lo < t < hi)
    return dict(
        wave=tag,
        requests=len(inputs),
        prompt_tokens=len(inputs[0]),
        generated=total,
        seconds=elapsed,
        output_tok_s=total / elapsed,
        last_first_token_s=lo - start,
        overlap_s=max(0, hi - lo),
        overlap_decode_tok_s=active / (hi - lo) if hi - lo > 1 else None,
    )


async def main(args):
    import vllm
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.v1.engine.async_llm import AsyncLLM

    dp = 8 // args.tp
    inputs = prompts(args.samples, args.model, args.requests, args.context)
    common = dict(
        case=args.case,
        tp=args.tp,
        dp=dp,
        ep=8,
        custom_requested=bool(args.custom),
        prefix=bool(args.prefix),
        max_num_seqs=args.requests // dp,
        vllm=vllm.__version__,
        tuned=os.getenv("VLLM_TUNED_CONFIG_FOLDER"),
    )
    emit(args.folder, dict(**common, event="start"))
    opts = AsyncEngineArgs(
        model=args.model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        data_parallel_size=dp,
        enable_expert_parallel=True,
        distributed_executor_backend="mp",
        worker_extension_cls="q35_worker_probe.BenchmarkProbe",
        disable_custom_all_reduce=not args.custom,
        enable_prefix_caching=bool(args.prefix),
        enable_return_routed_experts=True,
        enable_chunked_prefill=True,
        max_num_seqs=args.requests // dp,
        max_num_batched_tokens=20480,
        gpu_memory_utilization=0.9,
        scheduling_policy="priority",
        seed=42,
        disable_log_stats=False,
    )
    engine = AsyncLLM.from_engine_args(opts)
    try:
        short = [row[:144] for row in inputs]
        await wave(engine, dp, short, 32, "warmup")
        emit(args.folder, dict(**common, event="probe_before", workers=await engine.collective_rpc("q35_probe")))
        for tag, batch in [("short", short), ("long", inputs)]:
            stats = await wave(engine, dp, batch, args.decode, tag)
            emit(args.folder, dict(**common, event="measurement", **stats))
        emit(args.folder, dict(**common, event="probe_after", workers=await engine.collective_rpc("q35_probe")))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("case")
    p.add_argument("--model", required=True)
    p.add_argument("--samples", required=True, type=Path)
    p.add_argument("--tp", required=True, type=int, choices=(2, 4))
    p.add_argument("--custom", required=True, type=int, choices=(0, 1))
    p.add_argument("--prefix", type=int, default=0, choices=(0, 1))
    p.add_argument("--requests", type=int, default=512)
    p.add_argument("--context", type=int, default=8192)
    p.add_argument("--decode", type=int, default=1024)
    args = p.parse_args()
    if args.requests % (8 // args.tp) or args.requests < 8 or args.context < 144 or args.decode < 1:
        p.error("need equal per-engine request counts, context >= 144 and positive decode length")
    asyncio.run(main(args))
