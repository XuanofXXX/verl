#!/usr/bin/env python3
"""汇总评测结果，按 pass rate 过滤训练集。

支持两种评测格式：
  1. 全量 8-roll 格式（eval_dapo_pass_rate.py / results.jsonl）: n_correct 精确
  2. 序贯早停格式（eval_dapo_pass_rate_seq.py / results_seq.jsonl）:
     - censored=False 且 n_correct==8: 精确 8/8 全对（太简单）
     - censored=True: n_correct = 首次失败前的连续成功数（真实 pass rate 下界）

过滤产物：
  - filtered_no8of8:   去掉 8/8 全对（GRPO 零梯度、太简单）
  - filtered_1to7of8:  再去掉 0/8（seq 格式下为「roll 1 即失败」，同样是零梯度）

用法:
  python filter_dapo_by_pass_rate.py --data dapo-17k.parquet \
      --results out/results_seq.jsonl --out-dir out/
"""

import argparse
import json
import os
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--results", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-rolls", type=int, default=8)
    p.add_argument(
        "--topup-results",
        default=None,
        help="可选: 8192 预算补测结果 (results_seq.jsonl)，按 q_index 合并。"
        "4096 下被截断失败的题在 8192 下可能是 8/8，需并入可去除集合",
    )
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    table = pq.read_table(args.data)
    rows = table.to_pylist()

    results = {}
    with open(args.results) as f:
        for line in f:
            r = json.loads(line)
            results[r["index"]] = r
    n_scored = len(results)
    is_seq = any("censored" in r for r in results.values())
    print(f"[filter] questions: {len(rows)}, scored: {n_scored}, format: {'seq' if is_seq else 'full8'}")
    if n_scored < len(rows):
        print(f"[filter] WARNING: 评测未完成，仅覆盖 {n_scored/len(rows)*100:.1f}%，按已覆盖部分生成报告")

    scored_idx = sorted(results.keys())

    # 合并 8192 补测结果（按 q_index join）：截断失败的题在 8192 下重测出的 8/8 并入可去除集合
    topup_8of8 = set()
    if args.topup_results:
        qidx_to_row = {rows[i]["extra_info"]["index"]: i for i in range(len(rows))}
        n_topup = 0
        with open(args.topup_results) as f:
            for line in f:
                r = json.loads(line)
                n_topup += 1
                if r["n_correct"] == args.n_rolls and not r["censored"]:
                    topup_8of8.add(qidx_to_row[r["q_index"]])
        print(f"[filter] 8192 补测: {n_topup} 题，其中 8/8 全对 {len(topup_8of8)} 题并入可去除集合")
        for i in topup_8of8:
            results[i] = {**results[i], "n_correct": args.n_rolls, "censored": False,
                          "pass_rate_lb": 1.0, "budget": 8192, "topup_8of8": True}

    n8 = 0
    dist = Counter()  # n_correct（seq 下为下界）
    for i in scored_idx:
        r = results[i]
        dist[r["n_correct"]] += 1
        if r["n_correct"] == args.n_rolls:
            n8 += 1

    print("\n[filter] n_correct 分布（seq 格式下非 8/8 为下界）:")
    for k in range(args.n_rolls + 1):
        bar = "#" * max(dist[k] * 60 // max(max(dist.values()), 1), 1 if dist[k] else 0)
        print(f"  {k}/{args.n_rolls}: {dist[k]:6d} ({dist[k]/n_scored*100:5.1f}%) {bar}")

    # sample-level 统计（seq 下无法精确，给出近似口径）
    if is_seq:
        n0 = dist[0]
        print(f"\n[filter] 8/8 全对（太简单，精确判定）: {n8} ({n8/n_scored*100:.1f}%)")
        print(f"[filter] roll1 即失败（0/8 下界，大概率全错）: {n0} ({n0/n_scored*100:.1f}%)")
        print(f"[filter] 中间带（1-7 连续对后失败，pass rate 下界 1/8~7/8）: {n_scored-n8-n0}")
    else:
        mean_acc = sum(r["n_correct"] for r in results.values()) / (n_scored * args.n_rolls)
        print(f"\n[filter] 整体 sample-level acc: {mean_acc:.4f}")

    budgets = Counter(r.get("budget", "?") for r in results.values())
    print(f"[filter] token 预算: {dict(budgets)}")

    # scored 全量（未评测题 pass_rate = -1）
    pass_col = [
        results[i].get("pass_rate", results[i].get("pass_rate_lb", -1.0)) if i in results else -1.0
        for i in range(len(rows))
    ]
    nc_col = [results[i]["n_correct"] if i in results else -1 for i in range(len(rows))]
    cens_col = [bool(results[i].get("censored", False)) if i in results else None for i in range(len(rows))]
    scored_tbl = (
        table.append_column("pass_rate", pa.array(pass_col, type=pa.float64()))
        .append_column("n_correct", pa.array(nc_col, type=pa.int64()))
        .append_column("censored", pa.array(cens_col, type=pa.bool_()))
    )
    pq.write_table(scored_tbl, os.path.join(args.out_dir, "dapo-17k_scored.parquet"))

    keep_no8 = [i for i in scored_idx if results[i]["n_correct"] < args.n_rolls]
    keep_mid = [i for i in scored_idx if 0 < results[i]["n_correct"] < args.n_rolls]
    pq.write_table(table.take(keep_no8), os.path.join(args.out_dir, "dapo-17k_filtered_no8of8.parquet"))
    pq.write_table(table.take(keep_mid), os.path.join(args.out_dir, "dapo-17k_filtered_1to7of8.parquet"))
    print(f"\n[filter] 去掉 8/8 全对: {len(keep_no8)}/{n_scored} 保留 (去掉 {n_scored-len(keep_no8)})")
    print(f"[filter] 去掉 8/8 和 0/8: {len(keep_mid)}/{n_scored} 保留 (去掉 {n_scored-len(keep_mid)})")

    rep = os.path.join(args.out_dir, "REPORT.md")
    with open(rep, "w") as f:
        f.write("# DAPO-17k pass-rate 评测报告\n\n")
        f.write("- 模型: Qwen3-30B-A3B-Instruct-2507（初始 policy）\n")
        f.write(f"- 采样: 逐题序贯 roll（上限 {args.n_rolls} 次）, temperature=1.0, top_p=1.0, top_k=-1（与训练 rollout 一致）\n")
        f.write(f"- token 预算: {dict(budgets)}（训练 MAX_RESPONSE_LENGTH=8192；4096 为加速的保守预算：8/8@4096 ⊆ 8/8@8192）\n")
        if args.topup_results:
            f.write(f"- 8192 补测: 4096 下因截断失败的题用训练预算 8192 重测，8/8 者已并入可去除集合\n")
        f.write("- 打分: verl math_dapo.compute_score（与训练 reward 完全同款）\n")
        f.write(f"- 覆盖: {n_scored}/{len(rows)} 题 ({n_scored/len(rows)*100:.1f}%)\n\n")
        f.write("## 每题正确率分布\n\n")
        if is_seq:
            f.write("| 连续答对次数 | 题数 | 占比 | 含义 |\n|---|---|---|---|\n")
            meaning = {
                0: "第 1 roll 即失败（真实 pass rate 下界 0）",
                **{k: f"连续 {k} 对后失败（真实 pass rate 下界 {k}/8）" for k in range(1, args.n_rolls)},
                args.n_rolls: "8/8 全对（精确，太简单 → 建议去除）",
            }
            for k in range(args.n_rolls + 1):
                f.write(f"| {k} | {dist[k]} | {dist[k]/n_scored*100:.1f}% | {meaning[k]} |\n")
        else:
            f.write("| n_correct | 题数 | 占比 |\n|---|---|---|\n")
            for k in range(args.n_rolls + 1):
                f.write(f"| {k}/{args.n_rolls} | {dist[k]} | {dist[k]/n_scored*100:.1f}% |\n")
        f.write("\n## 过滤产物\n\n")
        f.write(f"- `dapo-17k_scored.parquet`: 全量 {len(rows)} 题 + pass_rate/n_correct/censored 列（未评测 = -1）\n")
        f.write(f"- `dapo-17k_filtered_no8of8.parquet`: 去掉 8/8 全对，{len(keep_no8)} 题（推荐用于训练）\n")
        f.write(f"- `dapo-17k_filtered_1to7of8.parquet`: 去掉 8/8 和 roll1 即败，{len(keep_mid)} 题\n")
        f.write("\n## 注意\n\n")
        f.write("- 序贯早停：非 8/8 题的正确数是**下界**（首次失败即停），足够支撑「去简单」的过滤决策\n")
        f.write("- 响应样本见 `resp_sample_*_r*.txt`（前 16 题前 2 轮的完整响应）\n")
    print(f"\n[filter] 报告 -> {rep}")


if __name__ == "__main__":
    main()
