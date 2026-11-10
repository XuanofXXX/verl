# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Plot measured margin/error pairs and actual unordered expert-set mismatches."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .common import digest, write_json


def boundary(values, k):
    values = np.sort(values, axis=-1)
    return values[:, -k] - values[:, -k - 1]


def routing_geometry(scores, config):
    """Reconstruct Ling's group mask; preserve captured FP32 score values."""
    scores = np.asarray(scores, dtype=np.float64)
    groups, selected = config["n_group"], config["topk_group"]
    experts, k = scores.shape[1], config["num_experts_per_tok"]
    if experts % groups or not 0 < selected < groups or not 0 < k < selected * experts // groups:
        raise ValueError("Expected a nontrivial group and expert boundary")
    grouped = scores.reshape(len(scores), groups, experts // groups)
    # Two FP32 operands, one FP32 addition, matching the native group reduction.
    group_scores = np.sort(grouped, axis=-1)[:, :, -2:].astype(np.float32).sum(-1).astype(np.float64)
    chosen = np.sort(np.argsort(group_scores, axis=-1, kind="stable")[:, -selected:], axis=-1)
    group_mask = np.zeros((len(scores), groups), dtype=bool)
    np.put_along_axis(group_mask, chosen, True, axis=-1)
    mask = np.repeat(group_mask, experts // groups, axis=-1)
    candidates = np.where(mask, scores, -np.inf)
    return {
        "group_scores": group_scores,
        "chosen_groups": chosen,
        "mask": mask,
        "group_margin": boundary(group_scores, selected),
        "expert_margin": boundary(candidates, k),
    }


def selection_valid(scores, indices, geometry):
    """Accept all exact-tie choices, but reject choices outside reconstructed groups."""
    indices = np.asarray(indices)
    if indices.ndim != 2 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("Expert indices must be an integer matrix")
    if np.any(indices < 0) or np.any(indices >= scores.shape[1]):
        raise ValueError("Expert indices outside global expert range")
    if np.any(np.diff(np.sort(indices, axis=-1), axis=-1) == 0):
        raise ValueError("Repeated expert within a Top-k set")
    candidates = np.where(geometry["mask"], scores, -np.inf)
    cutoff = np.sort(candidates, axis=-1)[:, -indices.shape[1]]
    chosen = np.take_along_axis(scores, indices, axis=-1)
    in_groups = np.take_along_axis(geometry["mask"], indices, axis=-1).all(-1)
    return in_groups & (chosen.min(-1) >= cutoff)


def compare(a, b, config):
    """a is training/reference; b is inference. Error is measured, not injected."""
    x, y = np.asarray(a["scores"], dtype=np.float64), np.asarray(b["scores"], dtype=np.float64)
    ai, bi = np.asarray(a["indices"]), np.asarray(b["indices"])
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != config["num_experts"]:
        raise ValueError("Router score shapes do not match config")
    if ai.shape != bi.shape or ai.shape != (len(x), config["num_experts_per_tok"]):
        raise ValueError("Native Top-k shapes do not match")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite routing scores")
    ga, gb = routing_geometry(x, config), routing_geometry(y, config)
    valid_a, valid_b = selection_valid(x, ai, ga), selection_valid(y, bi, gb)
    same_groups = (ga["chosen_groups"] == gb["chosen_groups"]).all(-1)
    mismatch = (np.sort(ai, axis=-1) != np.sort(bi, axis=-1)).any(-1)
    overlap = (ai[:, :, None] == bi[:, None, :]).any(-1).mean(-1)
    error = np.abs(x - y)
    group_error = np.abs(ga["group_scores"] - gb["group_scores"]).max(-1)
    expert_error = np.where(ga["mask"], error, 0).max(-1)
    expert_eligible = same_groups & valid_a & valid_b
    group_safe = ga["group_margin"] > 2 * group_error
    expert_safe = ga["expert_margin"] > 2 * expert_error
    za = np.asarray(a["logits"], dtype=np.float64)
    zy = np.asarray(b["logits"], dtype=np.float64)
    probabilities = 1 / (1 + np.exp(-np.clip(za, -700, 700)))
    mass_a = np.take_along_axis(probabilities, ai, axis=-1).sum(-1)
    mass_b = np.take_along_axis(probabilities, bi, axis=-1).sum(-1)
    result = {
        "group_margin": ga["group_margin"],
        "group_error": group_error,
        "expert_margin": ga["expert_margin"],
        "expert_error": expert_error,
        "score_error_linf": error.max(-1),
        "raw_logit_margin": boundary(za, config["num_experts_per_tok"]),
        "raw_logit_error_linf": np.abs(za - zy).max(-1),
        "mismatch": mismatch,
        "expert_overlap": overlap,
        "same_groups": same_groups,
        "native_selection_valid": valid_a & valid_b,
        "expert_eligible": expert_eligible,
        "group_safe": group_safe,
        "expert_safe": expert_safe,
        "group_bound_violation": group_safe & ~same_groups,
        "expert_bound_violation": expert_eligible & expert_safe & mismatch,
        "joint_safe": group_safe & expert_safe & valid_a & valid_b,
        "gate_mass_regret": np.where(mismatch, 1 - mass_b / mass_a, 0.0),
    }
    if "hidden" in a and "hidden" in b:
        ha, hb = a["hidden"], b["hidden"]
        ha = np.asarray(ha.float() if hasattr(ha, "float") else ha, dtype=np.float64)
        hb = np.asarray(hb.float() if hasattr(hb, "float") else hb, dtype=np.float64)
        if ha.shape != hb.shape or len(ha) != len(x):
            raise ValueError("Router hidden-state shapes do not match")
        result["hidden_relative_l2"] = np.linalg.norm(ha - hb, axis=-1) / np.maximum(
            np.linalg.norm(ha, axis=-1), 1e-300
        )
    return result


def validate_pair(a, b, sample, checkpoint, *, require_common_hidden=False):
    if a["metadata"]["checkpoint_identity"] != checkpoint or b["metadata"]["checkpoint_identity"] != checkpoint:
        raise ValueError("Different checkpoint identities")
    if a["metadata"]["weight_checks"] != b["metadata"]["weight_checks"]:
        raise ValueError("Native router weights/bias do not match")
    for payload in [a, b]:
        if payload["sample"] != sample or digest(sample["input_ids"]) != sample["tokens_sha256"]:
            raise ValueError("Fixed token sequence identity mismatch")
        expected = np.arange(sample["prefix_length"] - 1, len(sample["input_ids"]) - 1)
        if not np.array_equal(np.asarray(payload["positions"]), expected):
            raise ValueError("Missing, repeated, or shifted source token positions")
    if set(a["layers"]) != set(b["layers"]):
        raise ValueError("Different captured MoE layers")
    if require_common_hidden:
        for layer in a["layers"]:
            ha, hb = a["layers"][layer]["hidden"], b["layers"][layer]["hidden"]
            ha = np.asarray(ha.float() if hasattr(ha, "float") else ha)
            hb = np.asarray(hb.float() if hasattr(hb, "float") else hb)
            if not np.array_equal(ha, hb):
                raise ValueError(f"Common-hidden control has different inputs at layer {layer}")


def summarize(rows):
    n = len(rows)

    def count(key):
        return sum(bool(r[key]) for r in rows)

    eligible = [r for r in rows if r["expert_eligible"]]
    safe = [r for r in rows if r["joint_safe"]]
    mismatched = [r for r in rows if r["mismatch"]]
    return {
        "token_layer_pairs": n,
        "mismatches": count("mismatch"),
        "mismatch_ratio": count("mismatch") / n,
        "mean_expert_overlap": float(np.mean([r["expert_overlap"] for r in rows])),
        "reconstructed_group_changes": n - count("same_groups"),
        "native_selection_reconstruction_disagreements": n - count("native_selection_valid"),
        "group_safe_pairs": count("group_safe"),
        "group_bound_violations": count("group_bound_violation"),
        "expert_eligible_pairs": len(eligible),
        "expert_bound_violations": count("expert_bound_violation"),
        "joint_safe_pairs": len(safe),
        "actual_mismatches_in_joint_safe_region": sum(r["mismatch"] for r in safe),
        "group_margin_p50": float(np.median([r["group_margin"] for r in rows])),
        "expert_margin_p50_same_groups": float(np.median([r["expert_margin"] for r in eligible])) if eligible else None,
        "score_error_linf_p50": float(np.median([r["score_error_linf"] for r in rows])),
        "score_error_linf_p95": float(np.quantile([r["score_error_linf"] for r in rows], 0.95)),
        "gate_mass_regret_mean": float(np.mean([r["gate_mass_regret"] for r in rows])),
        "gate_mass_regret_mismatch_mean": float(np.mean([r["gate_mass_regret"] for r in mismatched]))
        if mismatched
        else None,
        "gate_mass_regret_mismatch_abs_p95": float(np.quantile([abs(r["gate_mass_regret"]) for r in mismatched], 0.95))
        if mismatched
        else None,
        "hidden_relative_l2_p50": float(np.median([r["hidden_relative_l2"] for r in rows]))
        if "hidden_relative_l2" in rows[0]
        else None,
    }


def plot_scatter(rows, path, checkpoint_label):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)
    for rowidx, mode in enumerate(["end_to_end", "common_hidden"]):
        selected = [r for r in rows if r["comparison"] == mode]
        for col, family in enumerate(["group", "expert"]):
            ax = axes[rowidx, col]
            rs = selected if family == "group" else [r for r in selected if r["expert_eligible"]]
            for mismatch, color, label in [
                (False, "#2166ac", "Actual Top-8 match"),
                (True, "#d73027", "Actual Top-8 mismatch"),
            ]:
                part = [r for r in rs if r["mismatch"] == mismatch]
                ax.scatter(
                    [r[f"{family}_margin"] for r in part],
                    [r[f"{family}_error"] for r in part],
                    s=9 if mismatch else 5,
                    alpha=0.65 if mismatch else 0.22,
                    c=color,
                    label=f"{label}: {len(part):,}",
                    rasterized=True,
                )
            if family == "group":
                changed = [r for r in rs if not r["same_groups"]]
                ax.scatter(
                    [r["group_margin"] for r in changed],
                    [r["group_error"] for r in changed],
                    marker="x",
                    s=17,
                    linewidths=0.5,
                    color="#984ea3",
                    alpha=0.5,
                    label=f"Reconstructed group mask changed: {len(changed):,}",
                    rasterized=True,
                )
            first = [r for r in rs if r["first_mismatch"]]
            if first and mode == "end_to_end":
                ax.scatter(
                    [r[f"{family}_margin"] for r in first],
                    [r[f"{family}_error"] for r in first],
                    s=28,
                    facecolors="none",
                    edgecolors="#111111",
                    linewidths=0.65,
                    label=f"First mismatching layer: {len(first):,}",
                    rasterized=True,
                )
            limit = max([r[f"{family}_{key}"] for r in rs for key in ["margin", "error"]], default=1e-7) * 1.3
            line = np.geomspace(1e-10, max(limit, 1e-8), 200)
            ax.plot(line, line / 2, "k--", lw=1.2, label="Error = Margin / 2")
            ax.set_xscale("symlog", linthresh=1e-8)
            ax.set_yscale("symlog", linthresh=1e-8)
            ax.set_xlim(left=0)
            ax.set_ylim(bottom=0)
            ax.set_xlabel(f"Training {family} margin (captured score units)")
            ax.set_ylabel(f"Max |training - inference| {family} score error")
            scope = (
                "Native packed forward vs cached decode"
                if mode == "end_to_end"
                else "Same vLLM hidden states + native MCore router"
            )
            ax.set_title(f"{scope}\n{family.capitalize()} boundary | n={len(rs):,}", fontsize=10)
            ax.grid(alpha=0.2)
            ax.legend(fontsize=7, loc="upper left")
    fig.suptitle(
        f"{checkpoint_label.split(';')[0]} | Fixed tokens, no optimizer updates\n"
        "Dashed line certifies the plotted boundary only; stable groups alone do not guarantee identical Top-8",
        fontsize=12,
    )
    fig.savefig(path, dpi=180)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def plot_layers(rows, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for mode, color, label in [
        ("end_to_end", "#d73027", "Native paths"),
        ("common_hidden", "#2166ac", "Same hidden states"),
    ]:
        selected = [r for r in rows if r["comparison"] == mode]
        layers = sorted({r["layer"] for r in selected})
        rates = [np.mean([r["mismatch"] for r in selected if r["layer"] == layer]) for layer in layers]
        axes[0].plot(layers, np.array(rates) * 100, marker=".", color=color, label=label)
        bounds = [0, 0.25, 0.5, 1, 2, 4, 8, np.inf]
        labels, probabilities, counts = [], [], []
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            part = []
            for r in selected:
                if not r["expert_eligible"]:
                    continue
                m, e = r["expert_margin"], r["expert_error"]
                ratio = (2 * e / m) if m > 0 else np.inf
                if lo <= ratio < hi or (np.isinf(hi) and np.isinf(ratio)):
                    part.append(r)
            labels.append(f"{lo:g}–{hi:g}")
            counts.append(len(part))
            probabilities.append(np.mean([r["mismatch"] for r in part]) * 100 if part else np.nan)
        axes[1].plot(range(len(labels)), probabilities, marker="o", color=color, label=label)
        for idx, (rate, count) in enumerate(zip(probabilities, counts, strict=True)):
            if np.isfinite(rate):
                axes[1].annotate(
                    f"n={count}",
                    (idx, rate),
                    xytext=(0, 7 if mode == "end_to_end" else 24),
                    textcoords="offset points",
                    fontsize=7,
                    ha="center",
                    color=color,
                )
    axes[0].set(xlabel="MoE layer index (zero based)", ylabel="Actual Top-8 mismatch (%)", title="Mismatch by layer")
    axes[1].set_xticks(range(len(labels)), labels)
    axes[1].set(
        xlabel="Risk ratio R = 2 × score error / expert margin",
        ylabel="Actual Top-8 mismatch (%)",
        title="Same reconstructed groups; native selection validated",
    )
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_report(out, summary, manifest):
    from html import escape

    table = []
    for mode, label in [("end_to_end", "真实训推路径"), ("common_hidden", "相同 hidden state")]:
        s = summary[mode]
        table.append(
            f"<tr><td>{label}</td><td>{s['token_layer_pairs']:,}</td>"
            f"<td>{s['mismatches']:,} / {s['mismatch_ratio']:.3%}</td>"
            f"<td>{s['score_error_linf_p50']:.3e}</td>"
            f"<td>{s['score_error_linf_p95']:.3e}</td>"
            f"<td>{s['actual_mismatches_in_joint_safe_region']}</td></tr>"
        )
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Ling Router Margin vs Numerical Error</title>
<style>body{max-width:1100px;margin:40px auto;padding:0 24px;font:16px/1.8 system-ui;color:#233047}
img{width:100%;height:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:8px;border:1px solid #dce1ea;text-align:left}code{background:#f3f5fa;padding:2px 5px}
h1{font-size:28px}h2{font-size:21px;margin-top:32px}.note{background:#f3f5fa;padding:16px}</style>
<h1>Ling：Margin vs Numerical Error</h1>
<p>CHECKPOINT_LABEL。冻结权重，固定相同 token 序列，两端均无优化器更新。
共 SAMPLE_COUNT 个固定片段、POSITION_COUNT 个预测位置；具体位置和分段见 manifest.json。</p>
<table><tr><th>比较</th><th>Token × 层</th><th>实际 Top-8 mismatch</th>
<th>最大分数误差 P50</th><th>最大分数误差 P95</th><th>联合稳定区中的 mismatch</th></tr>
TABLE_ROWS</table>
<h2>散点图怎么读</h2><img src="margin_vs_error.png" alt="Margin vs error">
<p>每一个点是一个 token 在一个 MoE 层上的路由决策。横轴越靠左，决策边界越接近平分；
纵轴越高，两端分数差异越大。坐标接近对数刻度，零附近用线性刻度保留精确零值。</p>
<ul><li>蓝色：两端实际选择的 8 个专家集合相同；红色：至少一个专家不同。忽略专家排列顺序。</li>
<li>黑圈：这个预测位置沿深度首次观察到 mismatch 的层。它不能排除历史 token 已经存在的差异。</li>
<li>紫色叉：根据捕获分数重建出的候选组集合不同；不是 fused kernel 内部组 mask 的直接读回。</li>
<li>上排：Megatron V1 的完整 packed forward 对比 vLLM 的 prefill + cached decode。
即使输入 token 相同，hidden state 仍可能因上游数值路径不同而不同。</li>
<li>下排：把同一份 vLLM hidden state 喂给原生 Megatron router。
router 权重和 bias 数值与 checkpoint 一致，用于隔离 router 计算及选择路径的差异。</li></ul>
<p>Ling 先计算 <code>s = sigmoid(logits) + expert_bias</code>，将每组最高两个 s 相加选组，
再在入选组内选 8 个专家。因此左列看第 4、5 名 group score 的差；右列看候选专家第 8、9 名的差。
右列仅显示候选组相同、且实际选择与重建分数一致的点。</p>
<p>虚线为 <code>error = margin / 2</code>。若边界两侧各最多移动 ε，最坏情况下间隔减少 2ε，
所以 <code>margin &gt; 2ε</code> 足以保证该边界的候选集合不变。线上方只意味着存在翻转可能，
并不意味着一定翻转。最大误差取所有候选的最大绝对差，是一个保守上界。</p>
<p class="note">左列线下的红点可以正常存在：组保持一致，但组内专家仍可能互换。
只有在相同候选组和一致的选择定义下，右列线下的红点才值得检查对齐或分数重建。
fused kernel 的内部 sigmoid 舍入没有被直接导出，工具会另报选择重建不一致的数量。</p>
<h2>层号和风险比怎么看</h2><img src="mismatch_diagnostics.png" alt="Mismatch diagnostics">
<p>左图显示各层实际 mismatch 比例。真实路径随深度恶化，而相同 hidden state 的曲线很低时，
支持进一步检查上游激活和误差传播；这并不单独定位到某个 attention 或归一化 kernel。</p>
<p>右图定义 <code>R = 2 × error / margin</code>：R &lt; 1 是充分稳定区；
R ≥ 1 是可能翻转区。每个点标注该区间样本数，不能把少量样本的比例当成总体概率。
margin 为零时不存在严格稳定间隔，即使本次实际选择恰好一致，也不能据此认证稳定。</p>
<h2>其它指标和解释边界</h2>
<p><code>expert_overlap</code> 表示 8 个专家中相同的比例。更换一个专家时是 7/8，
但集合 mismatch 已经计为 1。<code>gate_mass_regret</code> 用同一套训练端 sigmoid 分数比较
两套专家集合的总分损失；它不是任务准确率，也不保证更换的专家功能相同。</p>
<p>不要仅靠放大原始 logits 的数值判断稳健性改善；需要让 margin 相对于误差增大。
Ling 的 sigmoid、bias 和组选组会使简单缩放同时改变路由和混合权重。
若引入 margin 正则，仍需独立检查数学准确率、输出分布、专家负载和吞吐。</p>
<p class="note">这是指定 checkpoint 的单 GPU 诊断（TP=CP=PP=EP=1），没有复现正式 actor 的 EP=8，
也没有测试训练更新过程。采样片段有限，点之间相关，不能直接外推为整个数学数据集的失败率。
error 是本次比较实测的差异，不能据此认证所有未来 batch shape 都满足相同误差上界。</p>
<p><a href="token_layer_metrics.csv">逐 token 数据 CSV</a> · <a href="summary.json">汇总与运行口径 JSON</a> ·
<a href="manifest.json">固定 token 清单</a> · <a href="margin_vs_error.pdf">可导出 PDF</a></p>
</html>"""
    html = html.replace("CHECKPOINT_LABEL", escape(summary["checkpoint"]))
    html = html.replace("SAMPLE_COUNT", str(len(manifest["samples"])))
    positions = sum(len(s["input_ids"]) - s["prefix_length"] for s in manifest["samples"])
    html = html.replace("POSITION_COUNT", str(positions))
    html = html.replace("TABLE_ROWS", "".join(table))
    (out / "reading_guide.html").write_text(html)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    manifest = json.loads((out / "manifest.json").read_text())
    rows = []
    engine_settings = {}
    for mode, prefix in [("end_to_end", "megatron"), ("common_hidden", "common_hidden")]:
        for sample in manifest["samples"]:
            a = torch.load(out / f"{prefix}_{sample['id']}.pt", weights_only=True)
            b = torch.load(out / f"vllm_{sample['id']}.pt", weights_only=True)
            for payload in [a, b]:
                meta = payload["metadata"]
                engine_settings[meta["engine"]] = {
                    k: v for k, v in meta.items() if k not in ["weight_checks", "checkpoint", "checkpoint_identity"]
                }
            validate_pair(a, b, sample, manifest["checkpoint_identity"], require_common_hidden=mode == "common_hidden")
            seen = np.zeros(len(a["positions"]), dtype=bool)
            for layer in sorted(a["layers"]):
                metrics = compare(a["layers"][layer], b["layers"][layer], manifest["config"])
                for i, pos in enumerate(a["positions"].tolist()):
                    record = {
                        "comparison": mode,
                        "sample": sample["id"],
                        "layer": layer,
                        "position": pos,
                        "input_token_id": sample["input_ids"][pos],
                        "next_token_id": sample["input_ids"][pos + 1],
                        "response_offset": sample["response_offset"] + i,
                        "first_mismatch": bool(metrics["mismatch"][i] and not seen[i]),
                        "training_experts": " ".join(map(str, sorted(a["layers"][layer]["indices"][i].tolist()))),
                        "inference_experts": " ".join(map(str, sorted(b["layers"][layer]["indices"][i].tolist()))),
                    }
                    record.update({k: v[i].item() for k, v in metrics.items()})
                    rows.append(record)
                seen |= metrics["mismatch"]
    with (out / "token_layer_metrics.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "checkpoint": manifest["checkpoint_label"],
        "checkpoint_identity": manifest["checkpoint_identity"],
        "engine_settings": engine_settings,
        "notes": [
            "Single GPU TP=CP=PP=EP=1; does not reproduce production actor EP=8 layout.",
            "End-to-end error includes upstream activation differences; it is not isolated router roundoff.",
            "Group masks/scores are reconstructed; actual expert sets come from native engine selectors.",
            "Fused selector internal sigmoid/group arithmetic is not directly exposed; "
            "reconstruction disagreements are reported.",
            "Gate-mass regret is a proxy at fixed training logits; it is not task accuracy or output divergence.",
            "R<1 guarantees the reconstructed candidate ranking only; R>=1 does not guarantee mismatch.",
        ],
    }
    for mode in ["end_to_end", "common_hidden"]:
        selected = [r for r in rows if r["comparison"] == mode]
        summary[mode] = summarize(selected)
        summary[mode]["samples"] = {
            s["id"]: summarize([r for r in selected if r["sample"] == s["id"]]) for s in manifest["samples"]
        }
        summary[mode]["first_mismatch_layers"] = {
            str(layer): sum(r["first_mismatch"] for r in selected if r["layer"] == layer)
            for layer in sorted({r["layer"] for r in selected})
        }
    write_json(out / "summary.json", summary)
    plot_scatter(rows, out / "margin_vs_error.png", manifest["checkpoint_label"])
    plot_layers(rows, out / "mismatch_diagnostics.png")
    write_report(out, summary, manifest)
    print(
        json.dumps(
            {
                k: {kk: vv for kk, vv in v.items() if kk not in ["samples", "first_mismatch_layers"]}
                for k, v in summary.items()
                if k in ["end_to_end", "common_hidden"]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
