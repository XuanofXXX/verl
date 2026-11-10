# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Replot archived Qwen3.5 plain Top-k captures, without running GPU inference.

python -m tools.router_margin.qwen35 --source output/diagnostics/fixed_checkpoint_20261029 \
    --out output/diagnostics/qwen35_margin_20261101
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .analyze import boundary
from .common import write_json

COMPARISONS = ("native_paths", "fp32_paths", "same_input_precision")


def check_selection(logits, indices, k):
    indices = np.asarray(indices)
    if indices.shape != (len(logits), k) or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Top-k indices must be an aligned integer matrix")
    if np.any(indices < 0) or np.any(indices >= logits.shape[-1]):
        raise ValueError("Expert index outside router range")
    if np.any(np.diff(np.sort(indices, axis=-1), axis=-1) == 0):
        raise ValueError("Duplicate expert within a token")
    cutoff = np.sort(logits, axis=-1)[:, -k]
    selected = np.take_along_axis(logits, indices, axis=-1)
    if np.any(selected.min(-1) < cutoff):
        raise ValueError("Captured experts are not an optimal plain Top-k set")


def compare_topk(reference, other, reference_ids, other_ids, k=8):
    """Compare observed expert sets, accepting all exact-tie choices as valid."""
    x, y = np.asarray(reference, dtype=np.float64), np.asarray(other, dtype=np.float64)
    if x.ndim != 2 or x.shape != y.shape or not 0 < k < x.shape[-1]:
        raise ValueError("Router logits must have matching token/expert shapes")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite router logits")
    ai, bi = np.asarray(reference_ids), np.asarray(other_ids)
    check_selection(x, ai, k)
    check_selection(y, bi, k)
    margin = boundary(x, k)
    other_margin = boundary(y, k)
    delta = y - x
    error = np.abs(delta).max(-1)
    # A common offset cannot change a plain Top-k ranking. This tighter bound
    # is exported separately; the primary plots use the raw maximum error.
    centered_error = (delta.max(-1) - delta.min(-1)) / 2
    mismatch = (np.sort(ai, axis=-1) != np.sort(bi, axis=-1)).any(-1)
    safe = margin > 2 * error
    ratio = np.full(len(x), np.inf)
    np.divide(2 * error, margin, out=ratio, where=margin > 0)
    return {
        "margin": margin,
        "other_margin": other_margin,
        "error_linf": error,
        "centered_error_linf": centered_error,
        "risk_ratio": ratio,
        "mismatch": mismatch,
        "overlap": (ai[:, :, None] == bi[:, None, :]).any(-1).mean(-1),
        "reference_tie": margin == 0,
        "other_tie": other_margin == 0,
        "safe": safe,
        "bound_violation": safe & mismatch,
    }


def merge_response_shards(payloads, sample, *, layers=40, experts=256, k=8):
    """Merge PP/CP shards only at response source positions; exclude padding."""
    start = sample["prefix_length"] - 1
    count = len(sample["input_ids"]) - sample["prefix_length"]
    result, coverage = {}, {}
    for payload in payloads:
        if payload["sample"] != sample["id"]:
            raise ValueError("Wrong sample in Megatron shard")
        positions = payload["positions"].numpy()
        valid = (positions >= start) & (positions < start + count)
        destination = positions[valid] - start
        if len(np.unique(destination)) != len(destination):
            raise ValueError("Repeated response source position within a shard")
        for layer, tensors in payload["layers"].items():
            if not 0 <= layer < layers:
                raise ValueError("Unexpected global layer index")
            if layer not in result:
                result[layer] = {
                    "logits": np.empty((count, experts), dtype=np.float32),
                    "indices": np.empty((count, k), dtype=np.int64),
                }
                coverage[layer] = np.zeros(count, dtype=np.uint8)
            if coverage[layer][destination].any():
                raise ValueError("Response position covered by more than one PP/CP shard")
            coverage[layer][destination] += 1
            for key in ["logits", "indices"]:
                tensor = tensors[key]
                if tensor.shape[0] != len(positions):
                    raise ValueError("Shard tensor and position lengths differ")
                result[layer][key][destination] = tensor[torch.from_numpy(valid)].float().numpy()
    if set(result) != set(range(layers)) or any(not np.all(c == 1) for c in coverage.values()):
        raise ValueError("Missing response positions or global MoE layers")
    return result


def load_megatron(root, sample):
    files = sorted((root / "megatron_native").glob(f"{sample['id']}_routers_rank*.pt"))
    if len(files) != 4:
        raise ValueError("Expected the four archived PP/CP worker shards")
    return merge_response_shards(
        (torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in files), sample
    )


def load_vllm(path, sample, dtype):
    p = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if p["sample"] != sample["id"] or set(p["layers"]) != set(range(40)):
        raise ValueError("vLLM sample/layer identity mismatch")
    if not torch.equal(p["positions"], torch.arange(len(sample["input_ids"]) - 1)):
        raise ValueError("vLLM token source positions are shifted or incomplete")
    if set(p["dtypes"].values()) != {dtype}:
        raise ValueError("Archived vLLM gate precision differs from expected precision")
    checks = json.loads(path.with_name(f"{sample['id']}_capture_checks.json").read_text())
    if len(checks) != 2 or {c["rank"] for c in checks} != {0, 1}:
        raise ValueError("Missing vLLM worker capture checks")
    for check in checks:
        if not check["complete"] or check["tokens"] != len(sample["input_ids"]) - 1:
            raise ValueError("Incomplete vLLM capture")
        if set(check["gate_dtypes"]) != {str(i) for i in range(40)} or any(
            d != {"input": "torch.bfloat16", "output": dtype} for d in check["gate_dtypes"].values()
        ):
            raise ValueError("Actual gate input/output precision differs from requested control")
    source = slice(sample["prefix_length"] - 1, None)
    return {
        layer: {key: tensors[key][source].numpy().copy() for key in ["logits", "indices"]}
        for layer, tensors in p["layers"].items()
    }


def summarize(rows):
    mismatch = np.array([r["mismatch"] for r in rows])
    ratio = np.array([r["risk_ratio"] for r in rows])
    risk_bins = []
    for lo, hi in [(0, 1), (1, 2), (2, 4), (4, 8), (8, np.inf)]:
        mask = (ratio >= lo) & ((ratio < hi) | (np.isinf(hi) & np.isinf(ratio)))
        risk_bins.append(
            {
                "lo": lo,
                "hi": None if np.isinf(hi) else hi,
                "count": int(mask.sum()),
                "mismatches": int(mismatch[mask].sum()),
                "mismatch_ratio": float(mismatch[mask].mean()) if mask.any() else None,
            }
        )
    return {
        "token_layer_pairs": len(rows),
        "mismatches": int(mismatch.sum()),
        "mismatch_ratio": float(mismatch.mean()),
        "mean_expert_overlap": float(np.mean([r["overlap"] for r in rows])),
        "reference_margin_p50": float(np.median([r["margin"] for r in rows])),
        "error_linf_p50": float(np.median([r["error_linf"] for r in rows])),
        "error_linf_p95": float(np.quantile([r["error_linf"] for r in rows], 0.95)),
        "other_boundary_tie_ratio": float(np.mean([r["other_tie"] for r in rows])),
        "reference_boundary_ties": sum(r["reference_tie"] for r in rows),
        "safe_pairs": sum(r["safe"] for r in rows),
        "bound_violations": sum(r["bound_violation"] for r in rows),
        "tokens_with_any_set_difference": len({(r["sample"], r["position"]) for r in rows if r["mismatch"]}),
        "risk_bins": risk_bins,
    }


def plot(rows, out, steps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(steps), figsize=(5.1 * len(steps), 8.7), squeeze=False, constrained_layout=True)
    plotted = [r for r in rows if r["comparison"] in ("native_paths", "fp32_paths")]
    positive_margin = [r["margin"] for r in plotted if r["margin"] > 0]
    positive_error = [r["error_linf"] for r in plotted if r["error_linf"] > 0]
    xmin, xmax = min(positive_margin) * 0.7, max(positive_margin) * 1.4
    ymin, ymax = min(positive_error) * 0.7, max(positive_error) * 1.4
    xzero = any(r["margin"] == 0 for r in plotted)
    yzero = any(r["error_linf"] == 0 for r in plotted)
    for col, step in enumerate(steps):
        for rowidx, mode in enumerate(["native_paths", "fp32_paths"]):
            ax = axes[rowidx, col]
            part = [r for r in rows if r["step"] == step and r["comparison"] == mode]
            for mismatch, color, label in [(False, "#2166ac", "Top-8 same"), (True, "#d73027", "Top-8 differs")]:
                selected = [r for r in part if r["mismatch"] == mismatch]
                ax.scatter(
                    [r["margin"] for r in selected],
                    [r["error_linf"] for r in selected],
                    c=color,
                    s=5,
                    alpha=0.35 if mismatch else 0.13,
                    label=f"{label}: {len(selected):,}",
                    rasterized=True,
                )
            # Keep the first-layer marker on a separate plot, so the primary
            # scatter has only the two expert-set colors and the safety line.
            limit = max(max(r["margin"], r["error_linf"]) for r in part) * 1.2
            xs = np.geomspace(1e-8, max(limit, 1e-7), 100)
            ax.plot(xs, xs / 2, "k--", lw=1, label="Error = Margin / 2")
            if xzero:
                ax.set_xscale("symlog", linthresh=xmin)
            else:
                ax.set_xscale("log")
            if yzero:
                ax.set_yscale("symlog", linthresh=ymin)
            else:
                ax.set_yscale("log")
            ax.set_xlim(0 if xzero else xmin, xmax)
            ax.set_ylim(0 if yzero else ymin, ymax)
            if xzero:
                # Separate the exact-tie tick at zero from the first log tick.
                exponents = range(int(np.ceil(np.log10(xmin * 10))), int(np.floor(np.log10(xmax))) + 1, 2)
                powers = list(exponents)
                ax.set_xticks([0, *[10.0**power for power in powers]], ["0", *[f"$10^{{{p}}}$" for p in powers]])
            precision = "BF16" if mode == "native_paths" else "FP32"
            mismatch_ratio = np.mean([r["mismatch"] for r in part])
            ax.set_title(
                f"Checkpoint step {step} | Mismatch {mismatch_ratio:.2%}\n"
                f"Megatron FP32 vs actual vLLM {precision} gate",
                fontsize=10,
            )
            ax.set_xlabel("Reference margin: 8th - 9th router logit")
            if col == 0:
                ax.set_ylabel("Max absolute router-logit difference")
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(
        "Qwen3.5-35B-A3B | Plain Top-8 out of 256 experts; no group-selection boundary\n"
        "Archived fixed tokens: 2K / 4K / 8K / 16K prefixes; 40,960 token-layer decisions per panel",
        fontsize=12,
    )
    fig.savefig(out / "margin_vs_error.png", dpi=180)
    fig.savefig(out / "margin_vs_error.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for index, step in enumerate(steps):
        color = plt.get_cmap("tab10")(index)
        for mode, precision, style in [("native_paths", "BF16", "-"), ("fp32_paths", "FP32", "--")]:
            part = [r for r in rows if r["step"] == step and r["comparison"] == mode]
            axes[0].plot(
                range(40),
                [100 * np.mean([r["mismatch"] for r in part if r["layer"] == layer]) for layer in range(40)],
                color=color,
                linestyle=style,
                label=f"step {step} / {precision}",
            )
            bins = summarize(part)["risk_bins"]
            axes[1].plot(
                range(5),
                [100 * b["mismatch_ratio"] if b["count"] else np.nan for b in bins],
                color=color,
                linestyle=style,
                marker="o",
                label=f"step {step} / {precision}",
            )
    axes[0].set(xlabel="MoE layer index", ylabel="Actual expert-set mismatch (%)", title="Native paths by layer")
    axes[1].set_xticks(range(5), ["<1", "1–2", "2–4", "4–8", "≥8"])
    axes[1].set(
        xlabel="R = 2 × error / margin", ylabel="Actual expert-set mismatch (%)", title="Native paths by risk ratio"
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.savefig(out / "risk_and_layers.png", dpi=180)
    plt.close(fig)


def report(out, manifest, summaries):
    table, kl_table = [], []
    for step, modes in summaries.items():
        a, b = modes["native_paths"], modes["fp32_paths"]
        table.append(
            f"<tr><td>{step}</td><td>{a['mismatch_ratio']:.2%}</td>"
            f"<td>{b['mismatch_ratio']:.2%}</td><td>{a['other_boundary_tie_ratio']:.4%} / "
            f"{b['other_boundary_tie_ratio']:.4%}</td>"
            f"<td>{a['error_linf_p50']:.4g} / {b['error_linf_p50']:.4g}</td></tr>"
        )
        kl = manifest["archived_output_metrics"][step]
        kl_table.append(
            f"<tr><td>{step}</td><td>{kl['bf16_kl']:.6f}</td><td>{kl['fp32_kl']:.6f}</td>"
            f"<td>{kl['kl_reduction_percent']:.2f}%</td></tr>"
        )
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Qwen3.5 路由 Margin</title>
<style>body{max-width:1200px;margin:36px auto;padding:0 24px;font:16px/1.8 system-ui;color:#233047}
img{width:100%}th,td{padding:8px;border:1px solid #ccd3df}table{border-collapse:collapse}h1{font-size:27px}</style>
<h1>Qwen3.5：真实 BF16 / FP32 gate 的 Margin vs Error</h1>
<p>使用之前 CodeContests 实验保存的训练 checkpoint：STEP_LIST。
每个 checkpoint 有同一套 2K/4K/8K/16K 前缀，每个前缀固定 256 个预测位置，覆盖 40 层。
本次仅离线重分析已有原始 tensor，没有重新跑训练或 GPU 推理。</p>
<table><tr><th>Checkpoint</th><th>BF16 真实训推 mismatch</th><th>FP32 真实训推 mismatch</th>
<th>第8/9名平分 BF16 / FP32</th><th>最大误差 P50：BF16 / FP32</th></tr>TABLE</table>
<img src="margin_vs_error.png" alt="Margin vs error">
<p>这里直接从 256 个 routed experts 中选 8 个。横轴是参考端原始 router logits 第8名减第9名，
没有 Ling 的选组步骤。蓝点为相同专家集合，红点为不同专家集合，忽略排列顺序。</p>
<p>上排：Megatron FP32 router 对比原生 vLLM BF16 gate。下排：同一份 Megatron 参考，对比实际把
全部40层 routed-expert gate 改成 IEEE FP32 的 vLLM 前向。两排横轴使用相同的 Megatron margin，
每个点对应同一个 token × layer，纵轴共享刻度。红点变蓝表示专家集合与参考重新一致；
点向下表示 logits 最大绝对差变小，这两种改善不等价。</p>
<p>FP32 干预使用 hidden.float() 与相同 BF16 权重值转成 FP32 后进行 F.linear，禁用 gate 内的 TF32
和 autocast，输出保持 FP32 交给原生专家选择器。没有改 attention、专家参数或 shared-expert gate。
它提高计算精度，不能恢复 checkpoint 中已量化丢失的权重/hidden 信息。实际路由随之变化，后续层的
hidden 可以变化；因此两端误差包含上游差异，并非纯 gate GEMM 舍入误差。</p>
<p>原实验核验两张 vLLM 卡各40个 gate 权重与 checkpoint 一致，并执行 BF16 → FP32 → BF16 的同实例
回切控制；回切后被测 logits/logprobs 逐位一致。原来的同输入 FP32 shadow 对照仍保存在逐 token CSV
与 summary.json 的 same_input_precision 中，它使用原 BF16 路径的 hidden，不出现在本图下排。</p>
<p>误差 ε 是所有256个专家 logits 差的最大绝对值。虚线为 ε=margin/2。
线下满足 margin&gt;2ε，足以保证集合不变；线上仅代表可能翻转，不代表必然翻转。
FP32 参考边界恰好平分时不存在唯一参考集合，数量在 summary.json 中单独记录。</p>
<img src="risk_and_layers.png" alt="Risk ratio and layers">
<p>R=2ε/margin 是相对于边界间隔的误差量级，R&lt;1 为本次比较的充分稳定区。
大 R 仍可能不翻转，因为最大误差可能发生在无关专家上，或者移动方向没有跨过边界。
BF16 第8/9名平分会使最终选择依赖 tie-breaking，不能把这种情况解释成唯一专家偏好的改变。</p>
<p>数据来自两个代码题、四段固定上下文，点之间相关。旧实验软件版本与当前 Ling 诊断不同，
不能将两张图的数值差直接解释为模型之间的差距。Megatron TP1/PP2/CP2/EP2，vLLM TP2/EP2，
均为单请求诊断；未复现正式16卡训练的全部 batch shape 和并行设置。</p>
<table><tr><th>Checkpoint</th><th>BF16 输出 KL</th><th>FP32 输出 KL</th><th>KL 降幅</th></tr>KL_ROWS</table>
<p>这里的输出 KL 是 KL(vLLM || Megatron)，在每个上下文14个固定位置上比较完整词表分布，越小表示
输出越接近 Megatron。step300 即使路由改善，输出 KL 仍略升；路由一致率与输出一致性不是等价指标。
不一致率不等于模型准确率损失。扩大 margin 或提高 gate 精度是否改善任务效果、吞吐，仍需独立验证。</p>
<p>若用于在线 RL 权重同步，FP32 gate 权重缓存必须在每次同步后刷新；本次固定 checkpoint 的诊断
hook 不应原样复用到会不断更新权重的训练服务。</p><p>
<a href="manifest.json">checkpoint 和数据来源</a> · <a href="summary.json">汇总指标</a> ·
<a href="token_layer_metrics.csv">逐 token 数据</a> · <a href="margin_vs_error.pdf">图 PDF</a></p></html>"""
    html = html.replace("STEP_LIST", ", ".join(map(str, manifest["steps"])))
    (out / "reading_guide.html").write_text(html.replace("TABLE", "".join(table)).replace("KL_ROWS", "".join(kl_table)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", default=[180, 240, 300])
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    samples = json.loads((source / "samples.json").read_text())
    method = json.loads((source / "route_ablation/method.json").read_text())
    if hashlib.sha256((source / "samples.json").read_bytes()).hexdigest() != method["samples_sha256"]:
        raise ValueError("Fixed token manifest changed since archived capture")
    run_name = (
        "1021_110133_codecontests_checkers_multiturn_filtered_no_kl_qwen35_35b_a3b_"
        "grpo_piDrift_pp2cp2ep8_pl8rl20_ut0.5_g16_psxsmkfxrs7fieen"
    )
    run = Path(__file__).resolve().parents[2] / "output" / run_name
    with (source / "router_precision/checkpoint_summary.csv").open() as handle:
        previous = {int(r["checkpoint_step"]): r for r in csv.DictReader(handle)}
    manifest = {
        "model": "Qwen3.5-35B-A3B",
        "source": str(source),
        "steps": args.steps,
        "checkpoints": {str(s): str(run / f"checkpoint/global_step_{s}/actor/model/huggingface") for s in args.steps},
        "samples_sha256": method["samples_sha256"],
        "samples": [{k: v for k, v in s.items() if k != "input_ids"} for s in samples],
        "historical_method": json.loads((source / "method.json").read_text()),
        "precision_method": json.loads((source / "router_precision/method.json").read_text()),
        "archived_output_metrics": {
            str(s): {k: float(previous[s][k]) for k in ("bf16_kl", "fp32_kl", "kl_reduction_percent")}
            for s in args.steps
        },
        "archived_verification": json.loads((source / "router_precision/verification.json").read_text()),
        "note": (
            "Offline reuse of archived actual BF16/FP32 vLLM captures against the same Megatron reference. "
            "Primary plot uses actual paths. Same-input FP32 shadow is retained separately in CSV/summary."
        ),
    }
    write_json(out / "manifest.json", manifest)
    rows, summaries = [], {}
    for step in args.steps:
        precision = source / f"router_precision/step_{step}"
        checks = json.loads((precision / "weight_checks.json").read_text())
        if len(checks) != 2 or any(c["router_tensors_bitwise_equal"] != 40 for c in checks):
            raise ValueError("Missing archived checkpoint router readback checks")
        fp32_checks = json.loads((precision / "vllm_fp32/precision_checks.json").read_text())
        if len(fp32_checks) != 2 or any(
            c["router_precision"] != "fp32"
            or c["router_layers"] != 40
            or c["cached_router_weight_dtype"] != "torch.float32"
            or c["expert_parameter_dtype"] != "torch.bfloat16"
            for c in fp32_checks
        ):
            raise ValueError("Missing native FP32 intervention checks")
        root = source / f"route_ablation/step_{step}"
        for rank in range(4):
            cfg = json.loads((root / f"router_configs_rank{rank}.json").read_text())
            if any(
                v["score_function"] != "softmax" or v["pre_softmax"] or v["router_dtype"] != "fp32"
                for v in cfg.values()
            ):
                raise ValueError("Archived router is not the expected plain-logit Top-k")
        for sample in samples:
            native = load_megatron(root, sample)
            vf = precision / f"vllm_bf16/{sample['id']}_routers.pt"
            vllm = load_vllm(vf, sample, "torch.bfloat16")
            fp32 = load_vllm(precision / f"vllm_fp32/{sample['id']}_routers.pt", sample, "torch.float32")
            shadow = torch.load(
                precision / f"vllm_bf16/{sample['id']}_same_input_fp32.pt", weights_only=True, mmap=True
            )
            expected = torch.arange(sample["prefix_length"] - 1, len(sample["input_ids"]) - 1)
            if shadow["sample"] != sample["id"] or not torch.equal(shadow["positions"], expected):
                raise ValueError("Same-input shadow token identity mismatch")
            if set(shadow["logits"]) != set(range(40)):
                raise ValueError("Incomplete shadow layers")
            for directory in [root / "megatron_native", precision / "vllm_bf16", precision / "vllm_fp32"]:
                scored = json.loads((directory / f"{sample['id']}_scores.json").read_text())
                if scored["token_ids"] != sample["input_ids"][sample["prefix_length"] :]:
                    raise ValueError("Captured continuation token IDs differ from fixed sequence")
            for mode in COMPARISONS:
                seen = np.zeros(len(expected), dtype=bool)
                for layer in range(40):
                    is_shadow = mode == "same_input_precision"
                    ref = shadow["logits"][layer].numpy() if is_shadow else native[layer]["logits"]
                    ri = shadow["logits"][layer].topk(8, -1).indices.numpy() if is_shadow else native[layer]["indices"]
                    other = fp32 if mode == "fp32_paths" else vllm
                    vi = other[layer]["indices"]
                    metrics = compare_topk(ref, other[layer]["logits"], ri, vi)
                    for i, position in enumerate(expected.tolist()):
                        record = {
                            "step": step,
                            "comparison": mode,
                            "sample": sample["id"],
                            "prefix_length": sample["prefix_length"],
                            "layer": layer,
                            "position": position,
                            "input_token_id": sample["input_ids"][position],
                            "next_token_id": sample["input_ids"][position + 1],
                            "first_set_difference": bool(metrics["mismatch"][i] and not seen[i]),
                            "reference_experts": " ".join(map(str, sorted(ri[i].tolist()))),
                            "vllm_gate_precision": "fp32" if mode == "fp32_paths" else "bf16",
                            "vllm_experts": " ".join(map(str, sorted(vi[i].tolist()))),
                        }
                        record.update({k: v[i].item() for k, v in metrics.items()})
                        rows.append(record)
                    seen |= metrics["mismatch"]
            print("ALIGNED", step, sample["id"], flush=True)
        summaries[str(step)] = {
            mode: summarize([r for r in rows if r["step"] == step and r["comparison"] == mode]) for mode in COMPARISONS
        }
        for mode, precision_name in [("native_paths", "bf16"), ("fp32_paths", "fp32")]:
            expected_match = float(previous[step][f"{precision_name}_router_exact_match"])
            measured = summaries[str(step)][mode]
            if abs((1 - measured["mismatch_ratio"]) - expected_match) > 1e-12:
                raise ValueError("New response alignment disagrees with archived aggregate")
            if (
                abs(
                    measured["other_boundary_tie_ratio"]
                    - float(previous[step][f"{precision_name}_boundary_tie_fraction"])
                )
                > 1e-12
            ):
                raise ValueError("New boundary ties disagree with archived aggregate")
    with (out / "token_layer_metrics.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "summary.json", summaries)
    plot(rows, out, args.steps)
    report(out, manifest, summaries)
    print(json.dumps(summaries, indent=2), flush=True)


if __name__ == "__main__":
    main()
