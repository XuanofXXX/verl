# DAPO Math — Partial Ranked Snapshot (`2026-12-06 23:29`)

> **历史对照快照（非全量）**：新实验请优先使用全量版 `data/dapo_math_ranked_20261205/train.parquet`（16,288 条）。

## 说明

- 本目录的 `train.parquet` 是 `output/reward_profiling/math_dapo_8gpu_20261205/results.jsonl` 画像进行到前 12,480 条时导出的中途快照：去除 1,234 条全对题后保留 **11,246 条**（按 `pass_rate` 降序排列，其中 4,706 条至少答对 1 次，6,540 条为 0/4）。
- 12 月 7–9 日的部分 64bs Math Muon 对比作业（调用旧模板 `scripts/hope/math/qwen35/run_math_qwen35.sh`）使用了该版本，保留用于历史实验对齐与复现（详见 `docs/reports/experiment_index.md`）。
