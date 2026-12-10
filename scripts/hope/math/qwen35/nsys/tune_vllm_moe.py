"""Tune the Qwen3.5-35B-A3B BF16 EP8 expert pair. One process per GPU."""

import argparse
import itertools
import json
import os
import statistics
from pathlib import Path

# M is the token count after DP gather. Include small tails and both decode caps.
SIZES = (32, 64, 128, 256, 384, 512, 768, 1024)


def candidates():
    for m, (n, k, warps, stages), group in itertools.product(
        (16, 32, 64, 128),
        ((64, 32, 4, 3), (64, 64, 4, 3), (128, 32, 4, 3), (128, 64, 8, 2)),
        (1, 8),
    ):
        yield dict(
            BLOCK_SIZE_M=m,
            BLOCK_SIZE_N=n,
            BLOCK_SIZE_K=k,
            GROUP_SIZE_M=group,
            SPLIT_K=1,
            num_warps=warps,
            num_stages=stages,
        )


def measure(fn, reference, repeats):
    import torch

    for _ in range(3):
        out = fn()
    rel = ((out.float() - reference).norm() / reference.norm().clamp_min(1e-8)).item()
    if not rel < 0.01:
        raise ValueError(f"relative L2 error {rel}")
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(30):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 30)
    return statistics.median(times), rel


def tune(folder, m, smoke):
    import torch
    import triton
    import vllm
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.fused_moe import override_config
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts, get_config_file_name, get_default_config

    torch.manual_seed(42 + m)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    w1, w2 = rand(32, 1024, 2048) * 0.02, rand(32, 2048, 512) * 0.04
    mapping = torch.arange(256, device="cuda", dtype=torch.int32)
    mapping[32:] = -1
    baseline = get_default_config(m, 32, 512, 2048, 8, None)
    records = []
    with set_current_vllm_config(VllmConfig()), torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):

        def inputs(skew):
            x = rand(m, 2048)
            logits = torch.randn(m, 256, device="cuda")
            if skew:
                logits += torch.linspace(1, -1, 256, device="cuda").roll(112)
            weights, ids = logits.topk(8)
            weights, ids = weights.softmax(-1), ids.int()

            def run():
                return fused_experts(x, w1, w2, weights, ids, global_num_experts=256, expert_map=mapping)

            with override_config(baseline):
                ref = run().float()
            assert ref.norm().item() > 0
            return run, ref

        def test(cfg, sample, repeats):
            with override_config(cfg):
                us, err = measure(*sample, repeats)
            return dict(config=cfg, us=us, relative_l2=err)

        sample = inputs(False)
        for cfg in [baseline, *list(candidates())[: 1 if smoke else None]]:
            try:
                records.append(test(cfg, sample, 3))
            except Exception as exc:
                if cfg == baseline:
                    raise
                print("skipped", cfg, repr(exc), flush=True)
        if len(records) < 2:
            raise RuntimeError("no valid alternative")
        # Recheck on independent uniform and skewed routing. Keep defaults on small wins.
        samples = [inputs(False), inputs(True)]
        checks = []
        for cfg in [baseline, *[r["config"] for r in sorted(records, key=lambda r: r["us"])[:3]]]:
            if any(r["config"] == cfg for r in checks):
                continue
            trials = [test(cfg, s, 7) for s in samples]
            checks.append(dict(config=cfg, trials=trials, us=statistics.mean(t["us"] for t in trials)))
        base = checks[0]
        best = min(checks, key=lambda r: r["us"])
        if best["us"] > 0.97 * base["us"] or any(
            b["us"] > 1.05 * a["us"] for a, b in zip(base["trials"], best["trials"], strict=True)
        ):
            best = base
        result = dict(
            m=m,
            device=torch.cuda.get_device_name(),
            filename=get_config_file_name(32, 512, None),
            vllm=vllm.__version__,
            triton=triton.__version__,
            default_us=base["us"],
            selected_us=best["us"],
            speedup=base["us"] / best["us"],
            selected=best["config"],
            smoke=smoke,
        )
        print(json.dumps(result), flush=True)
        (folder / f"m{m}.json").write_text(json.dumps(dict(**result, screen=records, validation=checks), indent=2))


def merge(folder):
    from vllm.model_executor.layers.fused_moe.fused_moe import get_default_config

    rows = [json.loads((folder / f"m{m}.json").read_text()) for m in SIZES]
    if any(r["smoke"] for r in rows) or len({r["filename"] for r in rows}) != 1:
        raise ValueError("need a complete sweep on matching devices")
    cfg = {str(r["m"]): r["selected"] for r in rows}
    # vLLM uses nearest M. Preserve its default large-prefill and tiny-batch choices.
    for m in (1, 8, 2048, 4096, 8192, 20480):
        cfg[str(m)] = get_default_config(m, 32, 512, 2048, 8, None)
    dest = folder / "tuned"
    dest.mkdir(exist_ok=True)
    source = dest / rows[0]["filename"]
    source.write_text(json.dumps(cfg, indent=2) + "\n")
    # vLLM matches the exact device string. Only share this single-GPU BF16
    # kernel table between the two SXM4 80 GB variants, never collective settings.
    names = {"NVIDIA_A100-SXM4-80GB", "NVIDIA_A800-SXM4-80GB"}
    device = rows[0]["device"].replace(" ", "_")
    if device in names and device in source.name:
        (peer,) = names - {device}
        alias = dest / source.name.replace(device, peer)
        if not alias.exists() and not alias.is_symlink():
            alias.symlink_to(source.name)
        if alias.is_symlink() and alias.resolve() == source.resolve():
            print(f"{alias.name} reuses {source.name}, unverified on {peer}")
            (folder / "moe_provenance.json").write_text(
                json.dumps(
                    dict(
                        measured=source.name,
                        unverified_alias=alias.name,
                        vllm=rows[0]["vllm"],
                        triton=rows[0]["triton"],
                    ),
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    if args.merge:
        merge(args.folder)
    else:
        import torch

        rank = int(os.getenv("LOCAL_RANK", "0"))
        torch.cuda.set_device(rank)
        for m in (512,) if args.smoke else SIZES[rank :: int(os.getenv("LOCAL_WORLD_SIZE", "1"))]:
            tune(args.folder, m, args.smoke)
