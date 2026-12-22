# CodeContests 训练集，隔离 8568

2026-12-12 从 [原始排名集](../codecontests_ranked_psx27o1xrw45n801/README.md) 的 train.parquet 派生，按 extra_info.index 排除 8568（1516_C. Baby Ehab Partitions Again），从 6539 题减到 6538 题。保留其他题的顺序、字段、判题数据和画像。原文件、公开工具样例库与 LiveCodeBench 验证集保持不变。

[排查记录](../../docs/reports/2026-12-12-math-code-audit.md)中该题第 34 号测试反复触发 checker 超时。确认 checker 修复前，Qwen3.5 Code 默认使用此快照。可通过 TRAIN_DATA_PATH 显式指定原始排名集复现实验。
