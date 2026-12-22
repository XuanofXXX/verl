# DAPO Math 全对题复测集

从 [原始配置](../dapo_math_ranked_20261205/config.json) 指定的 dapo-17k.parquet 按 [画像记录](../../output/reward_profiling/math_dapo_8gpu_20261205/results.jsonl) 的零基 row 升序取 passed == samples == 16 的行，保留原字段、重复题及顺序。eval.parquet 共 1,629 行，extra_info.index 恰为原集减去[训练集](../dapo_math_ranked_20261205/train.parquet)。去除首尾空白后有 1,602 种题面，其中 30 种（33 行）与训练集相同。

复测每行采样 16 次，原始配置开启 thinking，temperature 和 top_p 均为 1，生成上限为 16,384 tokens，按 math_dapo 的 acc 统计。按原行分组，另报告去掉训练重题后的结果。16/16 是一次抽样结果，估计遗忘程度还需同配置重采基座。
