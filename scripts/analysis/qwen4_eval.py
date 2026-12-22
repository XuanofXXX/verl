"""One completion per AIME, LiveCodeBench and sampled CodeContests prompt on a single AFO node."""

import json
import os
import random
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pyarrow.parquet as pq

SEED = 20261212
SAMPLE = 256
LCB = Path("data/codecontests_livecodebench_v6")
TRAIN = Path("data/codecontests_ranked_psx27o1xrw45n801_quarantine_8568/train.parquet")


def datasets():
    tasks = {}
    for year in (24, 25, 26):
        tasks[f"aime{year}"] = pq.read_table(f"data/math/aime{year}.parquet").to_pylist()
    tasks["lcb6"] = pq.read_table(LCB / "livecodebench_v6.parquet").to_pylist()
    table = pq.read_table(TRAIN)
    indices = random.Random(SEED).sample(range(len(table)), SAMPLE)
    tasks["codecontests"] = table.take(indices).to_pylist()
    return tasks


def engine_args(model, directory):
    from vllm import EngineArgs

    # vLLM 0.29 names the QSA + PLE implementation Qwen4Exp. Keep the checkpoint read-only.
    config = json.loads((model / "config.json").read_text())
    assert config["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    config["model_type"] = "qwen4_exp"
    config["text_config"]["model_type"] = "qwen4_exp_text"
    config["vision_config"]["model_type"] = "qwen4_exp"
    (directory / "config.json").write_text(json.dumps(config))
    for src in model.glob("model*.safetensors*"):
        (directory / src.name).symlink_to(src)
    return EngineArgs(
        model=str(directory),
        skip_tokenizer_init=True,
        language_model_only=True,
        generation_config="vllm",
        tensor_parallel_size=4,
        distributed_executor_backend="mp",
        dtype="bfloat16",
        max_model_len=40960,
        max_num_seqs=128,
        max_num_batched_tokens=4096,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        compilation_config={"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"},
    )


def grade(row, final):
    if row["data_source"] in ("livecodebench_v6", "codecontests"):
        from examples.codecontests.livecodebench_reward import compute_score

        result = compute_score(
            row["data_source"],
            final,
            row["reward_model"]["ground_truth"],
            row["extra_info"],
            livecodebench_judge=LCB / "testing_util.py",
        )
        return float(result["acc"])
    from verl.utils.reward_score.math_verify import compute_score

    return compute_score(final, str(row["reward_model"]["ground_truth"])) if final.strip() else 0.0


def evaluate(out, rank, directory):
    from transformers import AutoTokenizer
    from vllm import LLMEngine, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    model = Path(os.environ["MODEL_PATH"])
    args = engine_args(model, directory)
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    start, stop = [tokenizer.tokenize_segment(s, allow_special=True)[0] for s in ("<think>", "</think>")]
    jobs = [(name, i, row) for name, rows in datasets().items() for i, row in enumerate(rows)]
    random.Random(SEED).shuffle(jobs)
    pending = {}
    for n, (name, i, row) in enumerate(jobs):
        if n % 2 != rank:
            continue
        ids = tokenizer.apply_chat_template(
            row["prompt"], tokenize=True, return_dict=False, reasoning_effort="high", add_generation_prompt=True
        )
        assert ids[-1] == start and len(ids) <= 8192, (name, i, len(ids), ids[-5:])
        pending[f"{name}-{i}"] = (name, row, ids, SEED + n)
    print(f"Prepared {len(pending)} requests")
    if os.getenv("CHECK_CONFIG"):
        print(args.create_engine_config())
        return

    engine = LLMEngine.from_engine_args(args)
    for key, (name, _, ids, seed) in pending.items():
        params = SamplingParams(
            max_tokens=16384 if name == "codecontests" else 32768,
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            seed=seed,
            stop_token_ids=[248046, 248044],
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        engine.add_request(key, {"prompt_token_ids": ids}, params)
    with (
        (out / f"answers_{rank}.jsonl").open("w", buffering=1) as answers,
        (out / f"scores_{rank}.jsonl").open("w", buffering=1) as scores,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        write_lock = threading.Lock()

        def score(record, row, final):
            try:
                record["pass"] = grade(row, final)
            except Exception as error:
                record["error"] = repr(error)
            with write_lock:
                scores.write(json.dumps(record) + "\n")

        futures = []
        while engine.has_unfinished_requests():
            for result in engine.step():
                if not result.finished:
                    continue
                name, row, _, seed = pending.pop(result.request_id)
                choice = result.outputs[0]
                ids = list(choice.token_ids)
                assert choice.finish_reason in ("stop", "length"), choice.finish_reason
                final = tokenizer.decode(ids[ids.index(stop) + 1 :], skip_special_tokens=True) if stop in ids else ""
                record = dict(
                    task=name,
                    key=result.request_id,
                    seed=seed,
                    index=row["extra_info"].get("index"),
                    finish=choice.finish_reason,
                    tokens=len(ids),
                    closed=stop in ids,
                    historical=row.get("pass_rate"),
                )
                answers.write(json.dumps(dict(record, final=final), ensure_ascii=False) + "\n")
                futures.append(pool.submit(score, record, row, final))
                if len(futures) % 10 == 0:
                    print(f"{len(futures)} generated, {len(pending)} left")
        assert not pending
        for future in futures:
            future.result()


def summary(out):
    records = [json.loads(line) for path in out.glob("scores_*.jsonl") for line in path.read_text().splitlines()]
    report = {}
    for name, rows in datasets().items():
        completed = [r for r in records if r["task"] == name]
        valid = [r for r in completed if "pass" in r]
        passed = sum(r["pass"] for r in valid)
        report[name] = dict(
            total=len(rows),
            graded=len(valid),
            passed=passed,
            rate=passed / len(valid) if valid else None,
            errors=len(completed) - len(valid),
            truncated=sum(r["finish"] == "length" for r in completed),
            unclosed=sum(not r["closed"] for r in completed),
        )
        if name == "codecontests" and valid:
            report[name]["qwen35_same_questions"] = sum(r["historical"] for r in valid) / len(valid)
    print(json.dumps(report, indent=2))
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return all(s["graded"] == s["total"] for s in report.values())


if __name__ == "__main__":
    output = Path(sys.argv[1])
    if sys.argv[2] == "summary":
        sys.exit(0 if summary(output) else 1)
    with tempfile.TemporaryDirectory(prefix="qwen4-eval-") as tmp:
        evaluate(output, int(sys.argv[2]), Path(tmp))
