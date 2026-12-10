"""Fixed-token native routing probe for the four Ling3 router ablations.

The capture subcommand uses vLLM on one GPU. It requests one output token,
so every captured route belongs to the common input, not a divergent output.
Dense layer 0 is excluded explicitly. No model parameters are modified.
"""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

VARIANTS = ("B0_R0", "B0_R75", "B75_R0", "B75_R75")


def digest_ids(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def prepare(args):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    records, by_input = [], defaultdict(list)
    for file in args.parquet:
        for row in pq.read_table(file).to_pylist():
            ids = tokenizer.apply_chat_template(
                row["prompt"], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
            )
            text = tokenizer.decode(ids, skip_special_tokens=True)
            by_input[text].append(row)
            records.append(
                {
                    "kind": "initial",
                    "split": row["extra_info"]["split"],
                    "game_files": [row["extra_info"]["game_file"]],
                    "token_ids": ids,
                }
            )
    rng = np.random.default_rng(20261116)
    skipped = 0
    for file in args.trajectory:
        rows = [json.loads(line) for line in Path(file).open()]
        for won in (False, True):
            candidates = [row for row in rows if bool(row["score"]) == won and row["input"] in by_input]
            rng.shuffle(candidates)
            used = set()
            selected = 0
            for row in candidates:
                if row["input"] in used:
                    continue
                source_rows = by_input[row["input"]]
                messages = [dict(m) for m in source_rows[0]["prompt"]]
                role = "assistant"
                # Saved JSONL omits special tokens; reconstruct a common chat
                # context, rather than claiming these are original trajectory IDs.
                for part in re.split(r"(HUMAN|ASSISTANT\n<think></think>)", row["output"]):
                    if part == "HUMAN":
                        role = "user"
                    elif part == "ASSISTANT\n<think></think>":
                        role = "assistant"
                    elif part:
                        if messages[-1]["role"] == role:
                            raise ValueError("Unexpected role order in archived trajectory")
                        messages.append({"role": role, "content": part})
                        if role == "user" and len(messages) >= 16:
                            break
                if messages[-1]["role"] != "user" or len(messages) < 4:
                    skipped += 1
                    continue
                ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
                )
                if len(ids) >= args.max_tokens:
                    skipped += 1
                    continue
                records.append(
                    {
                        "kind": "reconstructed_context",
                        "source_step": row["step"],
                        "source_success": won,
                        "source_uid": row["uid"],
                        "split": source_rows[0]["extra_info"]["split"],
                        "game_files": [r["extra_info"]["game_file"] for r in source_rows],
                        "turn": (len(messages) - 2) // 2 + 1,
                        "token_ids": ids,
                    }
                )
                used.add(row["input"])
                selected += 1
                if selected == args.contexts_per_outcome:
                    break
    for i, record in enumerate(records):
        record["id"] = f"{i:04d}"
        record["token_sha256"] = digest_ids(record["token_ids"])
        if not 0 < len(record["token_ids"]) < args.max_tokens:
            raise ValueError("Invalid probe length")
    corpus = output / "corpus.jsonl"
    corpus.write_text("".join(json.dumps(row) + "\n" for row in records))
    manifest = {
        "corpus_sha256": hashlib.sha256(corpus.read_bytes()).hexdigest(),
        "prompts": len(records),
        "tokens": sum(len(r["token_ids"]) for r in records),
        "max_tokens": max(len(r["token_ids"]) for r in records),
        "skipped_contexts": skipped,
        "unique_initial_texts": len(by_input),
        "initial_game_count": sum(r["kind"] == "initial" for r in records),
        "tokenizer": str(Path(args.model).resolve()),
        "sources": args.parquet + args.trajectory,
    }
    (output / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


def validate_routes(routes, token_count, num_layers=24, topk=8, num_experts=128):
    routes = np.asarray(routes)
    if routes.shape != (token_count, num_layers, topk):
        raise ValueError(f"Unaligned route capture: {routes.shape}, expected {(token_count, num_layers, topk)}")
    routes = routes[:, 1:, :].astype(np.int16)  # Layer 0 is a dense MLP; its capture buffer is unfilled.
    if np.any(routes < 0) or np.any(routes >= num_experts):
        raise ValueError("Invalid expert IDs")
    if np.any(np.diff(np.sort(routes, axis=-1), axis=-1) == 0):
        raise ValueError("Duplicate expert IDs: capture may contain an unfilled layer")
    return routes


def set_statistics(a, b):
    if a.shape != b.shape or a.ndim != 3:
        raise ValueError("Expected aligned [tokens, MoE layers, topk] tensors")
    a, b = np.sort(a, axis=-1), np.sort(b, axis=-1)
    if np.any(np.diff(a, axis=-1) == 0) or np.any(np.diff(b, axis=-1) == 0):
        raise ValueError("Expert sets must contain unique IDs")
    common = (a[..., :, None] == b[..., None, :]).any(axis=-1).sum(axis=-1)
    k = a.shape[-1]
    exact = common == k
    return {
        "tokens": len(a),
        "exact_count": exact.sum(axis=0),
        "overlap_sum": (common / k).sum(axis=0),
        "replaced_sum": (k - common).sum(axis=0),
        "jaccard_sum": (common / (2 * k - common)).sum(axis=0),
        "any_layer_changed_count": int((~exact).any(axis=1).sum()),
    }


def capture(args):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    corpus_path = Path(args.corpus)
    records = [json.loads(line) for line in corpus_path.open()]
    for r in records:
        if digest_ids(r["token_ids"]) != r["token_sha256"]:
            raise ValueError("Corpus token hash mismatch")
    model = Path(args.models) / args.variant
    config = json.loads((model / "config.json").read_text())
    if (config["num_hidden_layers"], config["first_k_dense_replace"], config["num_experts_per_tok"]) != (24, 1, 8):
        raise ValueError("This probe requires Ling3 tiny's 24-layer / 23-MoE / top-8 layout")
    engine_kwargs = dict(
        model=str(model.resolve()),
        tokenizer=str(model.resolve()),
        trust_remote_code=True,
        tensor_parallel_size=1,
        dtype="bfloat16",
        seed=42,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=8192,
        max_num_batched_tokens=8192,
        max_num_seqs=1,
        enforce_eager=True,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        enable_return_routed_experts=True,
    )
    if args.kv_cache_memory_bytes is not None:
        engine_kwargs["kv_cache_memory_bytes"] = args.kv_cache_memory_bytes
    llm = LLM(**engine_kwargs)
    params = SamplingParams(temperature=0, max_tokens=1, ignore_eos=True, seed=42)
    manifest = {
        "variant": args.variant,
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "engine": engine_kwargs,
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "hf_layer_ids": list(range(1, 24)),
        "topk": 8,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    repeats = []
    for i, r in enumerate(records):
        result = llm.generate([{"prompt_token_ids": r["token_ids"]}], params, use_tqdm=False)[0]
        if list(result.prompt_token_ids) != r["token_ids"]:
            raise ValueError("Engine changed the fixed input IDs")
        raw = result.outputs[0].routed_experts
        if raw is None:
            raise RuntimeError("vLLM did not return routed experts")
        routes = validate_routes(raw, len(r["token_ids"]))
        np.savez_compressed(
            out / f"{r['id']}.npz",
            routes=routes,
            token_sha256=r["token_sha256"],
            generated_token=result.outputs[0].token_ids,
        )
        # Estimate the within-model measurement floor using the same fixed input.
        if i < 8:
            second = llm.generate([{"prompt_token_ids": r["token_ids"]}], params, use_tqdm=False)[0]
            repeated = validate_routes(second.outputs[0].routed_experts, len(r["token_ids"]))
            np.savez_compressed(out / f"repeat_{r['id']}.npz", routes=repeated, token_sha256=r["token_sha256"])
            repeats.append({"id": r["id"], "exact": bool(np.array_equal(np.sort(routes), np.sort(repeated)))})
        if i % 20 == 0:
            print(json.dumps({"completed": i + 1, "total": len(records), "variant": args.variant}), flush=True)
    (out / "complete.json").write_text(json.dumps({"prompts": len(records), "repeats": repeats}, indent=2) + "\n")


def compare(args):
    root = Path(args.results)
    variants = getattr(args, "variants", None) or VARIANTS
    records = [json.loads(line) for line in Path(args.corpus).open()]
    corpus_hash = hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest()
    reference_engine = None
    repeat_checks = {}
    for variant in variants:
        if not (root / variant / "complete.json").exists():
            raise ValueError(f"Probe incomplete: {variant}")
        manifest = json.loads((root / variant / "manifest.json").read_text())
        if manifest["corpus_sha256"] != corpus_hash:
            raise ValueError("Cannot compare different corpora")
        settings = {k: v for k, v in manifest["engine"].items() if k not in ("model", "tokenizer")}
        settings.update({k: manifest[k] for k in ("vllm_version", "torch_version", "gpu", "hf_layer_ids", "topk")})
        if reference_engine is None:
            reference_engine = settings
        elif settings != reference_engine:
            raise ValueError("Probe engine/software/hardware settings differ")
        complete = json.loads((root / variant / "complete.json").read_text())
        if complete["prompts"] != len(records):
            raise ValueError("Incomplete prompt coverage")
        repeat_checks[variant] = complete["repeats"]
    pairs = [("B75_R75", "B75_R0"), ("B0_R0", "B0_R75"), ("B0_R0", "B75_R0"), ("B0_R75", "B75_R75")]
    report = {}
    for left, right in pairs:
        if left not in variants or right not in variants:
            continue
        groups = {}
        for r in records:
            with np.load(root / left / f"{r['id']}.npz") as f:
                a = f["routes"]
                if str(f["token_sha256"]) != r["token_sha256"]:
                    raise ValueError("Token hash mismatch")
            with np.load(root / right / f"{r['id']}.npz") as f:
                b = f["routes"]
                if str(f["token_sha256"]) != r["token_sha256"]:
                    raise ValueError("Token hash mismatch")
            for group, x, y in [
                (r["kind"], a, b),
                (r["kind"] + "/last64", a[-64:], b[-64:]),
                (r["kind"] + "/decision", a[-1:], b[-1:]),
            ]:
                stats = set_statistics(x, y)
                if group not in groups:
                    groups[group] = stats
                else:
                    for k, v in stats.items():
                        groups[group][k] += v
        report[f"{left}__{right}"] = {}
        for group, s in groups.items():
            n = s["tokens"]
            report[f"{left}__{right}"][group] = {
                "tokens": n,
                "any_layer_changed_fraction": s["any_layer_changed_count"] / n,
                "mean_expert_replacements": float(s["replaced_sum"].sum() / (23 * n)),
                "mean_set_exact_match": float(s["exact_count"].sum() / (23 * n)),
                "mean_overlap": float(s["overlap_sum"].sum() / (23 * n)),
                "mean_jaccard": float(s["jaccard_sum"].sum() / (23 * n)),
                "per_layer": [
                    dict(
                        hf_layer=i + 1,
                        exact_match=float(s["exact_count"][i] / n),
                        overlap=float(s["overlap_sum"][i] / n),
                        mean_replacements=float(s["replaced_sum"][i] / n),
                        jaccard=float(s["jaccard_sum"][i] / n),
                    )
                    for i in range(23)
                ],
            }
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    Path(args.output).with_name("routing_measurement_controls.json").write_text(
        json.dumps(
            {
                "corpus_sha256": corpus_hash,
                "common_engine_settings": reference_engine,
                "same_model_repeats": repeat_checks,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                pair: {group: {k: v for k, v in values.items() if k != "per_layer"} for group, values in groups.items()}
                for pair, groups in report.items()
            },
            indent=2,
        )
    )


def compare_repeats(args):
    """Require identical model/config and measure cross-process repeatability."""
    left, right = Path(args.reference), Path(args.repeat)
    a_manifest = json.loads((left / "manifest.json").read_text())
    b_manifest = json.loads((right / "manifest.json").read_text())
    if a_manifest != b_manifest:
        raise ValueError("Independent repeat must use the identical model and engine settings")
    corpus = Path(args.corpus)
    if hashlib.sha256(corpus.read_bytes()).hexdigest() != a_manifest["corpus_sha256"]:
        raise ValueError("Repeat corpus hash mismatch")
    records = [json.loads(line) for line in corpus.open()]
    for root in (left, right):
        if json.loads((root / "complete.json").read_text())["prompts"] != len(records):
            raise ValueError("Incomplete independent repeat")
    groups = {}
    generated_changed = 0
    for r in records:
        with np.load(left / f"{r['id']}.npz") as a, np.load(right / f"{r['id']}.npz") as b:
            if str(a["token_sha256"]) != r["token_sha256"] or str(b["token_sha256"]) != r["token_sha256"]:
                raise ValueError("Independent repeat token hash mismatch")
            generated_changed += int(not np.array_equal(a["generated_token"], b["generated_token"]))
            for group, x, y in (
                ("all_input", a["routes"], b["routes"]),
                (r["kind"], a["routes"], b["routes"]),
                ("decision", a["routes"][-1:], b["routes"][-1:]),
            ):
                s = set_statistics(x, y)
                if group not in groups:
                    groups[group] = s
                else:
                    for k, v in s.items():
                        groups[group][k] += v
    report = dict(
        reference=str(left.resolve()),
        repeat=str(right.resolve()),
        identical_manifest=True,
        prompts=len(records),
        generated_token_changes=generated_changed,
        groups={
            name: dict(
                tokens=s["tokens"],
                changed_token_layer_fraction=float(1 - s["exact_count"].sum() / (23 * s["tokens"])),
                any_layer_changed_fraction=s["any_layer_changed_count"] / s["tokens"],
                mean_expert_replacements=float(s["replaced_sum"].sum() / (23 * s["tokens"])),
                per_layer_changed_fraction=(1 - s["exact_count"] / s["tokens"]).tolist(),
            )
            for name, s in groups.items()
        },
    )
    Path(args.output).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--model", required=True)
    p.add_argument("--parquet", nargs="+", required=True)
    p.add_argument("--trajectory", nargs="+", default=[])
    p.add_argument("--contexts-per-outcome", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--output", required=True)
    p.set_defaults(func=prepare)
    c = commands.add_parser("capture")
    c.add_argument("--variant", choices=VARIANTS, required=True)
    c.add_argument("--models", required=True)
    c.add_argument("--corpus", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    c.add_argument("--kv-cache-memory-bytes", type=int)
    c.set_defaults(func=capture)
    s = commands.add_parser("compare")
    s.add_argument("--results", required=True)
    s.add_argument("--corpus", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--variants", nargs="+", choices=VARIANTS)
    s.set_defaults(func=compare)
    r = commands.add_parser("compare-repeats")
    r.add_argument("--reference", required=True)
    r.add_argument("--repeat", required=True)
    r.add_argument("--corpus", required=True)
    r.add_argument("--output", required=True)
    r.set_defaults(func=compare_repeats)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
