"""Evaluate paired Qwen thinking modes on the three local AIME splits."""

import asyncio
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import aiohttp
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from scripts.hope.reward_profiling import serve
from verl.utils.reward_score.math_verify import _verify_in_subprocess


async def main(out):
    cluster = json.loads(os.getenv("AFO_ENV_CLUSTER_SPEC", '{"index":0,"worker":["local"]}'))
    rank, workers = int(cluster["index"]), len(cluster["worker"])
    model = os.environ["MODEL_PATH"]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    base_url = os.getenv("AIME_EVAL_BASE_URL")
    seed_offset = int(os.getenv("AIME_SEED_OFFSET", "0"))
    args = SimpleNamespace(
        model=model,
        output_dir=out,
        tp=4,
        dp=2,
        ep="auto",
        max_tokens=32768,
        port=18491,
        base_url=base_url,
        served_model=Path(model).name,
    )
    jobs = []
    for year in (2024, 2025, 2026):
        rows = pq.read_table(f"data/math/aime{year % 100}.parquet").to_pylist()
        assert len(rows) == 30
        for i in range(rank, len(rows), workers):
            for thinking in (True, False):
                ids = tokenizer.apply_chat_template(
                    rows[i]["prompt"],
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                    tokenize=True,
                    return_dict=False,
                )
                prefix = tokenizer.decode(ids[-16:], skip_special_tokens=False).rstrip()
                assert prefix.endswith("<think>" if thinking else "</think>"), prefix
                jobs.append((year, i, thinking, ids, rows[i]["reward_model"]["ground_truth"]))

    async with aiohttp.ClientSession(
        base_url or f"http://127.0.0.1:{args.port}", timeout=aiohttp.ClientTimeout(total=7200)
    ) as client:
        async with serve(args, client) as name:

            async def complete(year, i, thinking, prompt, truth):
                payload = dict(
                    model=name,
                    prompt=prompt,
                    max_tokens=args.max_tokens,
                    temperature=0.6,
                    top_p=0.95,
                    top_k=-1,
                    repetition_penalty=1.0,
                    seed=seed_offset + year * 100 + i,
                    skip_special_tokens=False,
                )
                async with client.post("/v1/completions", json=payload) as response:
                    if not response.ok:
                        raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:400]}")
                    data = await response.json()
                choice = data["choices"][0]
                assert choice["finish_reason"] in ("length", "stop"), choice["finish_reason"]
                return dict(
                    year=year,
                    index=i,
                    seed=payload["seed"],
                    thinking=thinking,
                    truth=truth,
                    output=choice["text"],
                    finish=choice["finish_reason"],
                    tokens=data["usage"]["completion_tokens"],
                )

            with (out / "answers.jsonl").open("w", buffering=1) as journal:
                for n, future in enumerate(asyncio.as_completed([complete(*job) for job in jobs]), 1):
                    journal.write(json.dumps(await future, ensure_ascii=False) + "\n")
                    if n % 10 == 0:
                        print(f"generated {n}/{len(jobs)}", flush=True)
    results = []
    for line in (out / "answers.jsonl").read_text().splitlines():
        row = json.loads(line)
        text = row.pop("output")
        if tokenizer.eos_token:
            text = text.removesuffix(tokenizer.eos_token)
        final = text.rpartition("</think>")[2] if "</think>" in text else ("" if row["thinking"] else text)
        gold = r"\boxed{" + str(row["truth"]) + "}"
        row["final_score"] = _verify_in_subprocess(gold, final) if final.strip() else 0.0
        row["full_score"] = _verify_in_subprocess(gold, text) if final != text else row["final_score"]
        results.append(row)
    tmp = out / "scores.tmp"
    tmp.write_text(json.dumps(results, indent=2))
    tmp.replace(out / "scores.json")
    print(f"scored {len(results)} paired-mode answers")


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
