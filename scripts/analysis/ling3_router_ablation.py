"""Offline Ling3 checkpoint diagnostics and exact component-swap HF checkpoints.

Analysis runs on CPU. Composition copies tensor byte ranges without casting and
never modifies source checkpoints. Unchanged shards are linked, while mixed
shards are rewritten so loaders that scan every safetensors file see no duplicate
or stale tensor names. No GPU jobs are submitted by this script.
"""

import argparse
import csv
import json
import math
import re
import shutil
import struct
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


def family(key):
    if ".mlp.gate." in key:
        return "router_bias" if key.endswith("expert_bias") else "router_weight"
    if ".mlp.experts." in key:
        return "routed_experts"
    if ".mlp.shared_experts." in key:
        return "shared_experts"
    if ".mlp." in key:
        return "dense_mlp"
    if ".attention." in key:
        return "attention"
    if "embed" in key or "lm_head" in key:
        return "embeddings_head"
    return "norm_other"


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path).resolve()
        self.index = json.loads((self.path / "model.safetensors.index.json").read_text())
        self.weight_map = self.index["weight_map"]
        self.stack = ExitStack()
        self.files = {}

    def get(self, key):
        name = self.weight_map[key]
        if name not in self.files:
            self.files[name] = self.stack.enter_context(safe_open(self.path / name, framework="pt"))
        return self.files[name].get_tensor(key)

    def close(self):
        self.stack.close()


def compare_tensor(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"Incompatible tensors: {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
    n = a.numel()
    a, b = a.reshape(-1), b.reshape(-1)
    s0 = sd = changed = maximum = 0
    for start in range(0, n, 1048576):
        x = a[start : start + 1048576].float()
        y = b[start : start + 1048576].float()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Non-finite checkpoint weights")
        d = y - x
        s0 += x.square().sum(dtype=torch.float64).item()
        sd += d.square().sum(dtype=torch.float64).item()
        changed += torch.count_nonzero(d).item()
        maximum = max(maximum, d.abs().max().item())
    return dict(
        numel=n,
        changed=changed,
        changed_fraction=changed / n,
        base_l2_squared=s0,
        delta_l2_squared=sd,
        relative_l2=math.sqrt(sd / s0) if s0 else None,
        delta_absmax=maximum,
    )


def aggregate(rows):
    result = {}
    for group in sorted({r["family"] for r in rows}):
        selected = [r for r in rows if r["family"] == group]
        n = sum(r["numel"] for r in selected)
        s0 = sum(r["base_l2_squared"] for r in selected)
        sd = sum(r["delta_l2_squared"] for r in selected)
        result[group] = dict(
            tensors=len(selected),
            numel=n,
            changed_fraction=sum(r["changed"] for r in selected) / n,
            relative_l2=math.sqrt(sd / s0) if s0 else None,
            delta_absmax=max(r["delta_absmax"] for r in selected),
        )
    return result


def log_metrics(run):
    records = []
    for line in (run / "log_rank0.log").open(errors="replace"):
        line = re.sub(r"\x1b\[[0-9;]*m", "", line)
        match = re.search(r"\bstep:(\d+) - ", line)
        if not match:
            continue
        record = {"step": int(match[1])}
        for key, value in re.findall(r" - ([^ :]+):([^\s]+)", line):
            try:
                record[key] = float(re.sub(r"^np\.\w+\((.*)\)$", r"\1", value))
            except ValueError:
                pass
        records.append(record)
    return records


def validation(run):
    result = []
    for file in sorted((run / "val_data").glob("*.jsonl"), key=lambda x: int(x.stem)):
        rows = [json.loads(line) for line in file.open()]
        result.append(
            dict(
                step=int(file.stem),
                episodes=len(rows),
                successes=sum(r["score"] for r in rows),
                success_rate=sum(r["score"] for r in rows) / len(rows),
                mean_steps=sum(r["steps"] for r in rows) / len(rows),
            )
        )
    return result


def write_csv(path, rows):
    if rows:
        with path.open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def analyze(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    base = Checkpoint(args.base)
    runs = [Path(args.run)] + [Path(p) for p in args.compare_run]
    summary = {"base": str(base.path), "runs": []}
    for index, run in enumerate(runs):
        records = log_metrics(run)
        item = {"path": str(run.resolve()), "validation": validation(run), "metrics_file": f"metrics_{index}.json"}
        (out / item["metrics_file"]).write_text(json.dumps(records, indent=2) + "\n")
        item["checkpoints"] = []
        steps = sorted(int(p.name.removeprefix("global_step_")) for p in (run / "checkpoint").glob("global_step_*"))
        for step in steps:
            # Primary run: every checkpoint. Comparisons: matched final primary step,
            # or the comparison's last checkpoint when that step is unavailable.
            if index and step != (args.full_step if args.full_step in steps else max(steps)):
                continue
            ckpt = Checkpoint(run / f"checkpoint/global_step_{step}/actor/model/huggingface")
            if set(base.weight_map) != set(ckpt.weight_map):
                raise ValueError(f"Checkpoint key mismatch: {ckpt.path}")
            full = index == 0 and args.all_weights and step == args.full_step
            keys = (
                sorted(base.weight_map)
                if full
                else sorted(k for k in base.weight_map if family(k).startswith("router_"))
            )
            rows = []
            for i, key in enumerate(keys):
                rows.append({"key": key, "family": family(key), **compare_tensor(base.get(key), ckpt.get(key))})
                if full and i % 1000 == 0:
                    print(f"Comparing full checkpoint: {i}/{len(keys)} tensors", flush=True)
            filename = f"weights_run{index}_step{step}.csv"
            write_csv(out / filename, rows)
            item["checkpoints"].append(
                {"step": step, "coverage": "all" if full else "router", "csv": filename, "families": aggregate(rows)}
            )
            ckpt.close()
            print(json.dumps({"run": index, **item["checkpoints"][-1]}), flush=True)
        summary["runs"].append(item)
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    base.close()


def read_header(path):
    with path.open("rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(size)), 8 + size


def architecture_config(config):
    """Normalize the known Ling3 HF export serialization differences."""
    config = dict(config)
    for key in ("_name_or_path", "transformers_version", "torch_dtype", "dtype", "auto_map", "bos_token_id"):
        config.pop(key, None)
    if "model_type" not in config and config.get("architectures") == ["BailingMoeV3ForCausalLM"]:
        config["model_type"] = "bailing_hybrid"
    rope = config.get("rope_parameters")
    if rope == dict(
        partial_rotary_factor=config.get("partial_rotary_factor"),
        rope_theta=config.get("rope_theta"),
        rope_type="default",
    ):
        config.pop("rope_parameters")
    if config.get("rope_scaling") is None:
        config.pop("rope_scaling", None)
    return config


def compose(args):
    base, donor = Checkpoint(args.base), Checkpoint(args.donor)
    out = Path(args.output).resolve()
    if out.exists():
        raise ValueError(f"Refusing to overwrite existing destination: {out}")
    if set(base.weight_map) != set(donor.weight_map):
        raise ValueError("Base and donor must have exactly the same tensor keys")
    base_config = json.loads((base.path / "config.json").read_text())
    donor_config = json.loads((donor.path / "config.json").read_text())
    if architecture_config(base_config) != architecture_config(donor_config):
        raise ValueError("Model architectures/configurations differ")
    config_source = Path(args.config_source).resolve() if args.config_source else base.path
    if architecture_config(json.loads((config_source / "config.json").read_text())) != architecture_config(base_config):
        raise ValueError("Config source is incompatible with checkpoint architecture")
    selected = {k for k in base.weight_map if family(k) in args.components}
    if args.layers:
        layers = set(args.layers)
        selected = {k for k in selected if (m := re.search(r"\.layers\.(\d+)\.", k)) and int(m[1]) in layers}
    if not selected:
        raise ValueError("No tensor matched the requested components/layers")
    headers = {}

    def locate(checkpoint, key):
        file = checkpoint.path / checkpoint.weight_map[key]
        if file not in headers:
            headers[file] = read_header(file)
        header, offset = headers[file]
        return file, offset, header[key]

    for key in sorted(base.weight_map):
        _, _, a = locate(base, key)
        _, _, b = locate(donor, key)
        if a["shape"] != b["shape"] or a["dtype"] != b["dtype"]:
            raise ValueError(f"Tensor incompatible: {key}")
    out.mkdir(parents=True)
    for file in config_source.iterdir():
        if file.is_file() and file.suffix != ".safetensors" and file.name != "model.safetensors.index.json":
            # Small configuration/tokenizer files are private copies, not mutable links.
            shutil.copyfile(file, out / file.name)
    total_bytes = 0
    with ExitStack() as stack:
        sources = {}
        for shard in sorted(set(base.weight_map.values())):
            keys = sorted(k for k, v in base.weight_map.items() if v == shard)
            if donor.path == base.path or not (set(keys) & selected):
                (out / shard).symlink_to(base.path / shard)
                total_bytes += sum(
                    locate(base, k)[2]["data_offsets"][1] - locate(base, k)[2]["data_offsets"][0] for k in keys
                )
                continue
            header = {"__metadata__": {"format": "pt"}}
            locations = []
            offset = 0
            for key in keys:
                file, start, info = locate(donor if key in selected else base, key)
                begin, end = info["data_offsets"]
                header[key] = {**info, "data_offsets": [offset, offset + end - begin]}
                locations.append((file, start + begin, end - begin))
                offset += end - begin
            raw = json.dumps(header, separators=(",", ":")).encode()
            raw += b" " * (-len(raw) % 8)
            with (out / shard).open("xb") as target:
                target.write(struct.pack("<Q", len(raw)))
                target.write(raw)
                for file, start, size in locations:
                    if file not in sources:
                        sources[file] = stack.enter_context(file.open("rb"))
                    source = sources[file]
                    source.seek(start)
                    remaining = size
                    while remaining:
                        chunk = source.read(min(remaining, 8 * 1024 * 1024))
                        if not chunk:
                            raise OSError(f"Unexpected EOF: {file}")
                        target.write(chunk)
                        remaining -= len(chunk)
            total_bytes += offset
            print(f"Wrote mixed shard {shard}", flush=True)
    index = {"metadata": {**base.index.get("metadata", {}), "total_size": total_bytes}, "weight_map": base.weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    manifest = dict(
        base=str(base.path),
        donor=str(donor.path),
        config_source=str(config_source),
        components=args.components,
        layers=args.layers,
        selected_keys=sorted(selected),
        selected_count=len(selected),
        validation="all selected tensors checked exactly; all shard headers and key uniqueness checked",
    )
    actual = Checkpoint(out)
    seen = set()
    for file in out.glob("*.safetensors"):
        with safe_open(file, framework="pt") as f:
            for key in f.keys():
                if key in seen or base.weight_map[key] != file.name:
                    raise ValueError(f"Duplicate or misplaced tensor: {key}")
                seen.add(key)
    if seen != set(base.weight_map):
        raise ValueError("Composed checkpoint does not contain exactly the intended keys")
    for key in sorted(selected):
        if not torch.equal(actual.get(key), donor.get(key)):
            raise ValueError(f"Composition verification failed: {key}")
    (out / "ablation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    actual.close()
    base.close()
    donor.close()
    print(json.dumps({"output": str(out), "selected_count": len(selected)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    subs = parser.add_subparsers(dest="command", required=True)
    a = subs.add_parser("analyze")
    a.add_argument("--base", required=True)
    a.add_argument("--run", required=True)
    a.add_argument("--compare-run", action="append", default=[])
    a.add_argument("--output", required=True)
    a.add_argument("--all-weights", action="store_true")
    a.add_argument("--full-step", type=int, default=75)
    a.set_defaults(func=analyze)
    c = subs.add_parser("compose")
    c.add_argument("--base", required=True)
    c.add_argument("--donor", required=True)
    c.add_argument("--output", required=True)
    c.add_argument(
        "--components",
        nargs="+",
        required=True,
        choices=[
            "router_weight",
            "router_bias",
            "routed_experts",
            "shared_experts",
            "attention",
            "norm_other",
            "dense_mlp",
            "embeddings_head",
        ],
    )
    c.add_argument("--layers", nargs="+", type=int)
    c.add_argument("--config-source", help="Use identical canonical config/tokenizer files for every experimental cell")
    c.set_defaults(func=compose)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.func(args)


if __name__ == "__main__":
    main()
