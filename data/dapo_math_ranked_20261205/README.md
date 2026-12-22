# DAPO Math 17k — Qwen3.5-35B-A3B Reward-Profiled Ranked Dataset (`2026-12-05`)

本目录存放由 `scripts/hope/reward_profiling.py math` 对原始 DAPO-Math-17k 进行离线打分画像后的**完整版**训练集（从 `output/reward_profiling/math_dapo_8gpu_20261205/` 迁移）。

## 与普通 DAPO-17k 的区别

| 维度 | 普通 DAPO-17k (`dapo-17k.parquet`) | 本数据集 (`train.parquet`) |
|---|---|---|
| 总样本数 | 17,917 条 | **16,288 条**（过滤掉 1,629 条全对题） |
| 过滤策略 | 无过滤 | 两阶段自适应采样（初筛 4 次，4/4 全对才扩采到 16 次）；移除 `pass_rate == 1.0`（16/16 全对）的题目 |
| 样本顺序 | 原始顺序 | **按 `pass_rate` 降序排列（由易到难）**，同通过率按原行号稳定排序；其中 9,286 条 `pass_rate == 0.0` |
| 附加诊断列 | 无 | 新增 `passed`、`samples`、`pass_rate`、`mean_response_length`、`truncated_count`、`wrong_answer_count` |
| 训练建议 | 正常随机打乱 | 建议配合 `DATA_SHUFFLE=false`（或 `math_curriculum`）保留首轮由易到难顺序 |

## 生成配置

- 源数据：`dapo-17k.parquet`（SHA256 `e7321fc777e59f43f8b1ff39d6f24b1c9830590fc21de5910d210b12be26e11a`，17,917 行）
- 画像模型：`Qwen3.5-35B-A3B`（`thinking=true`, `temperature=1.0`, `top_p=1.0`, `max_tokens=16384`）
- 采样规模：14,643 题采样 4 次 + 3,274 题采样 16 次，共 110,956 条回答，平均长度 13,067 tokens
- 详细统计见同目录 `summary.json`、`config.json` 与 `pass_rate_histogram.png`

## 与 `data/dapo_math_8gpu_ranked_20261206_232906/` 的区别

- `dapo_math_8gpu_ranked_20261206_232906/train.parquet` 是画像中途导出的**部分快照**（仅覆盖前 12,480 题，去除 1,234 条全对题后剩 **11,246 条**，旧的 64bs 对比实验曾使用该版本）。
- 本目录为全量 17,917 题画像完成后的**最终完整版（16,288 条）**，也是 `scripts/hope/qwen35/run_qwen35.sh`（`DATA=math`）的默认训练集。
