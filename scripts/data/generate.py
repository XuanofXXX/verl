#!/usr/bin/env python3
"""
generate.py — 交互式混合训练数据集，输出为 ms-swift 格式 JSONL。

直接运行：
  python generate.py

─── 推荐配比（基于 20260630_gkd_x1_AI_audit 评测分析）────────────────────
  数据集                     建议采样   原因
  AI审核-其他骑手取错餐         5911 全量  达标充裕，全量即可
  AI审核-骑手诱导用户取消二期    8285 全量  达标充裕，全量即可
  AI审核-骑手诱导商家取消       2867 全量  由 1500 副本升级为全量
  骑手助手-诉求识别             5000 全量  勉强达标，保持即可
  骑手助手-违规识别            10000 采样  从 20000 降半，已远超阈值
  骑手助手-槽位识别            10000 采样  从 5000 增加；test2 precision=0.754 低于阈值 0.836
  骑手助手-问题场景识别         10000 全量  【关键】原本 0 条！评测分 0.753 vs 线上 0.982
  合计                        ~52063
─────────────────────────────────────────────────────────────────────────
"""

import json
import os
import random
import sys

import pandas as pd

# ─────────────────────────────────────────
# 数据源配置（新增数据源在此追加即可）
# ─────────────────────────────────────────
SOURCES = [
    # ── AI 审核任务 ────────────────────────────────────────────
    {
        "name": "AI审核-其他骑手取错餐",
        "data_source": "wrong_pick_up",
        "path": "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/fanhuichuan/data/sft_data/audit/judge_data_wrong_pick_up_0903_1015_train_nothink_1027_simplify.jsonl",
        "total": 5911,
    },
    {
        "name": "AI审核-骑手诱导用户取消（二期）",
        "data_source": "induce_user",
        "path": "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/yejinfeng03/induce_cancel/data/stage2/opt_for_bad_case/20250920_GPT_PM_train_prompt_update.jsonl",
        "total": 8285,
    },
    {
        # 换用全量数据集（2867条），之前副本只有 1500 条
        "name": "AI审核-骑手诱导商家取消",
        "data_source": "induce_merchant",
        "path": "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/shichengshun/data/AIReviewTestData/youdaoshangjia_train_dataset.jsonl",
        "total": 2867,
    },

    # ── 骑手助手任务 ───────────────────────────────────────────
    {
        "name": "骑手助手-诉求识别",
        "data_source": "suqiu",
        "path": "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/shichengshun/data/train/rider_assistant/suqiu/rider_assistant_suqiu_qwen3_nothink_swift_upsampling_5k.jsonl",
        "total": 5000,
    },
    {
        # 从 20000 降到 10000：违规识别已充分达标（P=0.950 >> 阈值 0.864）
        "name": "骑手助手-违规识别",
        "data_source": "weigui",
        "path": "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/shichengshun/data/train/rider_assistant/weigui/rider_assistant_weigui_qwen3_nothink_swift_20k.jsonl",
        "total": 20000,
        # 建议采样：10000（在交互式流程中手动输入）
    },
    {
        # 从 5k 升级到 13k 版本
        "name": "骑手助手-槽位识别（13k）",
        "data_source": "slot",
        "path": "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/shichengshun/data/train/rider_assistant/slot/rider_assistant_slot_qwen3_nothink_swift_13k_0801_unique.jsonl",
        "total": 12998,
        # 建议采样：10000
    },
    {
        # 【关键新增】问题场景识别完全缺失训练数据
        "name": "骑手助手-问题场景识别",
        "data_source": "problem_category",
        "path": "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/shichengshun/data/train/rider_assistant/get_problem_category/rider_assistant_get_problem_category_qwen3_nothink_swift_upsampling_10k.jsonl",
        "total": 10000,
    },
    {
        # 【Badcase 增强】AI审核-其他骑手取错餐
        "name": "AI审核-其他骑手取错餐-Badcase增强",
        "data_source": "wrong_pick_up",
        "path": "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/ms-swift-4.1.0/data/0706_wrong_pick_up_aug.jsonl",
        "total": 108,
    },
]

# ─────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────

def load_source(source: dict, n: int, rng: random.Random) -> list[dict]:
    """从数据源加载 n 条（n=0 表示全量）。

    返回 list[dict]，每条含 messages / data_source / task，供后续转 verl 行。
    """
    path = source["path"]
    name = source["name"]
    data_source = source["data_source"]

    if not os.path.exists(path):
        print(f"  [WARN] 文件不存在，跳过：{path}")
        return []

    records, errors = [], 0
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                errors += 1
                continue
            if "messages" not in obj:
                errors += 1
                continue
            records.append({
                "messages": obj["messages"],
                "data_source": data_source,
                "task": name,
            })

    if errors:
        print(f"  [WARN] {name}：{errors} 行解析错误已跳过")

    if n > 0 and len(records) > n:
        records = rng.sample(records, n)

    return records


def _extract_ground_truth(content: str) -> str:
    """从 assistant 内容中提取 JSON 片段（首个 { 到末个 }）。

    兼容 <think>...</think>\\n{json} 与裸 {json}；提取失败时返回原始内容。
    """
    s = content.strip()
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end != -1 and end > start:
        return s[start:end + 1].strip()
    return s


def to_verl_row(record: dict, idx: int) -> dict:
    """把一条 ms-swift 记录转成 verl RL parquet 行。

    schema: prompt / data_source / reward_model / extra_info / id / ability / domain
    （verl 低/高版本通用）。
    """
    messages = record["messages"]
    system_msg = next((m for m in messages if m.get("role") == "system"), None)
    user_msg = next((m for m in messages if m.get("role") == "user"), None)
    asst_msg = next((m for m in messages if m.get("role") == "assistant"), None)

    prompt = []
    if system_msg:
        prompt.append({"role": "system", "content": system_msg["content"]})
    if user_msg:
        prompt.append({"role": "user", "content": user_msg["content"]})

    ground_truth = _extract_ground_truth(asst_msg["content"]) if asst_msg else ""

    data_source = record["data_source"]
    return {
        "prompt": prompt,
        "data_source": data_source,
        "reward_model": {"ground_truth": ground_truth, "style": "rule"},
        "extra_info": {"task": record["task"], "data_source": data_source},
        "id": idx,
        "ability": "rider_audit",
        "domain": data_source,
    }


def ask(prompt: str, default: str = "") -> str:
    """带默认值的 input()，直接回车使用默认值。"""
    hint = f"（默认：{default}）" if default else ""
    try:
        val = input(f"{prompt}{hint}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n已取消。")
        sys.exit(0)
    return val if val else default


def ask_int(prompt: str, default: int, min_val: int = 0, max_val: int = None) -> int:
    """循环读取整数，直到合法。"""
    while True:
        raw = ask(prompt, str(default))
        try:
            val = int(raw)
        except ValueError:
            print(f"  请输入整数。")
            continue
        if val < min_val:
            print(f"  不能小于 {min_val}。")
            continue
        if max_val is not None and val > max_val:
            print(f"  不能大于 {max_val}。")
            continue
        return val


# ─────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("  训练数据 Mix 工具")
    print("=" * 60)

    # ── 1. 展示数据源列表 ────────────────────────────────────
    print("\n可用数据集：\n")
    print(f"  {'编号':<4}  {'数据集名称':<30}  {'条数':>6}")
    print(f"  {'─'*4}  {'─'*30}  {'─'*6}")
    for i, src in enumerate(SOURCES, 1):
        avail = "✓" if os.path.exists(src["path"]) else "✗"
        print(f"  {avail} {i:<3}  {src['name']:<30}  {src['total']:>6}")

    # ── 2. 选择数据集 ────────────────────────────────────────
    print()
    print("请输入要混合的数据集编号，多个用空格或逗号分隔，直接回车选全部：")
    raw = ask("编号", "")

    if raw == "":
        selected_idx = list(range(len(SOURCES)))
    else:
        tokens = raw.replace(",", " ").split()
        selected_idx = []
        for t in tokens:
            try:
                idx = int(t) - 1
                if 0 <= idx < len(SOURCES):
                    selected_idx.append(idx)
                else:
                    print(f"  [WARN] 编号 {t} 超出范围，已忽略")
            except ValueError:
                print(f"  [WARN] '{t}' 不是有效编号，已忽略")

    if not selected_idx:
        print("未选择任何数据集，退出。")
        sys.exit(0)

    selected = [SOURCES[i] for i in selected_idx]

    # ── 3. 各数据集采样条数 ──────────────────────────────────
    print()
    print("请为每个数据集指定采样条数（直接回车 = 全量）：\n")
    plan: list[tuple[dict, int]] = []  # (source, n)
    for src in selected:
        n = ask_int(
            f"  {src['name']}（最多 {src['total']} 条）",
            default=0,
            min_val=0,
            max_val=src["total"],
        )
        plan.append((src, n))

    # ── 4. 输出路径 ──────────────────────────────────────────
    print()
    output = ask("输出文件路径（.parquet，verl RL 格式）", "data/mix_output.parquet")

    # ── 5. 随机种子 ──────────────────────────────────────────
    seed = ask_int("随机种子", default=42)

    # ── 6. 确认 ─────────────────────────────────────────────
    print()
    print("─" * 60)
    print("  执行计划：")
    total_out = 0
    for src, n in plan:
        actual = n if n > 0 else src["total"]
        total_out += actual
        tag = "全量" if n == 0 else f"{n} 条"
        print(f"    {src['name']:<30}  {tag}")
    print(f"    {'─'*40}")
    print(f"    预计输出总量：{total_out} 条")
    print(f"    输出文件：{output}")
    print("─" * 60)
    confirm = ask("\n确认执行？(y/n)", "y")
    if confirm.lower() not in ("y", "yes", ""):
        print("已取消。")
        sys.exit(0)

    # ── 7. 加载 & 采样 ───────────────────────────────────────
    rng = random.Random(seed)
    all_records: list[dict] = []
    stats: list[tuple] = []

    print()
    for src, n in plan:
        print(f"加载：{src['name']} ...")
        records = load_source(src, n, rng)
        all_records.extend(records)
        tag = "全量" if n == 0 else f"{n} 条"
        print(f"  → 实际加载 {len(records)} 条（目标 {tag}）")
        stats.append((src["name"], n, len(records)))

    rng.shuffle(all_records)

    # ── 8. 写出 verl RL parquet ──────────────────────────────
    out_dir = os.path.dirname(output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    rows = [to_verl_row(rec, i) for i, rec in enumerate(all_records)]
    df = pd.DataFrame(rows)
    df.to_parquet(output, index=False)

    # 各 data_source 分布
    ds_counts = df["data_source"].value_counts().to_dict()

    # ── 9. 汇总 ──────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  完成！")
    print("=" * 60)
    col_w = max(len(s[0]) for s in stats) + 2
    for name, n, loaded in stats:
        tag = "全量" if n == 0 else f"{n} 条"
        print(f"  {name:<{col_w}}  {loaded:>5} 条")
    print(f"  {'─' * (col_w + 10)}")
    print(f"  {'合计':<{col_w}}  {len(all_records):>5} 条")
    print(f"\n  data_source 分布：")
    for ds, c in sorted(ds_counts.items()):
        print(f"    {ds:<20}  {c:>5} 条")
    print(f"\n  已写入 verl parquet：{output}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
