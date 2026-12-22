# CodeContests — Qwen3.5-35B-A3B Reward-Profiled Ranked Dataset (`psx27o1xrw45n801`)

本目录存放由 `scripts/hope/reward_profiling.py codecontests` 离线画像后的单轮基准训练集（从 `output/reward_profiling/codecontests_psx27o1xrw45n801/` 迁移），供 `scripts/hope/qwen35/run_qwen35.sh`（`DATA=code`）使用。

## 与原始筛选集的区别

| 维度 | 原始筛选集 (`codecontests_checkers_filtered_quarantine_20261022/train.parquet`) | 本数据集 (`train.parquet`) |
|---|---|---|
| 总样本数 | 7,057 条 | **6,539 条**（移除 508 条全对题 + 隔离 10 条 checker 异常题） |
| 样本顺序 | 原始顺序 | **按 `pass_rate` 降序排列（由易到难）**；其中 3,351 条为 0/16 |
| 附加诊断列 | 无 | 新增 `passed`、`samples`、`pass_rate`、`mean_response_length`、`truncated_count`、`wrong_answer_count`、`no_final_code_count`、`timeout_count`、`runtime_error_count`、`other_failure_count` |

## 生成配置与多轮加载说明

- 画像模型：`Qwen3.5-35B-A3B`（`thinking=true`, `samples=16`, `max_tokens=16384`, `temperature=1.0`, `top_p=1.0`），共 112,752 条回答
- 多轮训练（`CODECONTESTS_MULTITURN=1`）时，`examples.codecontests.multiturn_dataset.CodeContestsMultiturnDataset` 在加载阶段保留本表全部 6,539 行原始题面、顺序与隐藏测试，动态附加公开样例工具定义，无需预先复制一份多轮 parquet。
- 详细统计见同目录 `summary.json`、`config.json`、`checker_errors.jsonl` 与 `pass_rate_histogram.png`。
