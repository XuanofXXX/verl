# Qwen4-35B-A3B 单轮 Math 和 Code 评测

2026 年 12 月 12 日，[单机作业 psxb101xrw45n801](https://mlp.sankuai.com/ml/#/job/psxb101xrw45n801) 成功完成。每题生成一次，按通过题数除以题数估计 pass@1。521 条回答均有唯一对应的分数，无判题异常。[汇总](../../output/qwen4_math_code_psxb101xrw45n801/summary.json)和[主日志](../../output/qwen4_math_code_psxb101xrw45n801/log_rank0.log)位于共享盘。

| 数据 | 通过 | pass@1 | 达到输出上限 | 思考未闭合 | 平均输出 token |
|---|---:|---:|---:|---:|---:|
| AIME 2024 | 27/30 | 90.00% | 3 | 2 | 6,683 |
| AIME 2025 | 28/30 | 93.33% | 2 | 2 | 8,929 |
| AIME 2026 | 25/30 | 83.33% | 5 | 5 | 9,763 |
| AIME 合计 | 80/90 | 88.89% | 10 | 9 | 8,458 |
| LiveCodeBench v6 | 107/175 | 61.14% | 50 | 47 | 13,996 |
| CodeContests 训练集抽样 | 99/256 | 38.67% | 129 | 126 | 10,241 |

本轮所有达到上限的回答均未通过。AIME 的 10 道失分题全部截断。LiveCodeBench 另有 18 题、CodeContests 另有 28 题正常结束但未通过。截断与失分重合，延长输出后能挽回多少仍需对照实验。

## 当前 Code 训练集

从[排除 8568 后的训练集](../../data/codecontests_ranked_psx27o1xrw45n801_quarantine_8568/README.md) 6,538 题中，用 Python 3.12 的 `random.Random(20261212).sample(range(6538), 256)` 不放回抽样。题目按历史通过率排序，直接取前 256 道会偏向易题。

| 按 Qwen3.5 历史答题分组 | Qwen4 通过 | Qwen4 pass@1 | Qwen4 截断 |
|---|---:|---:|---:|
| 16 次均未通过 | 22/128 | 17.19% | 98 |
| 16 次至少通过一次 | 77/128 | 60.16% | 31 |

Qwen3.5-35B-A3B 在同一批题上的逐题通过率均值为 17.07%，在 6,538 题上的均值为 19.96%。Qwen4 在样本上高 21.61 个百分点。以题为单位配对重采样 20,000 次（NumPy default_rng，种子 20261212），Qwen4 通过率的 95% 分位区间为 32.81%–44.53%，差值区间为 +16.38 至 +26.93 个百分点。区间仅描述本次记录的题间波动。

[历史画像](../../data/codecontests_ranked_psx27o1xrw45n801/README.md)每题采样 16 次，temperature 1、top_p 1。两次均为单轮 16K，但采样设置和判分版本未完全对齐，且构造数据时移除了 Qwen3.5 全对题。差值仅供当前训练集选题参考，不能外推为通用代码能力提升，也不能直接对比 40K 多轮工具训练成绩。

## 复现

在仓库根目录运行 `run_afo scripts/hope/qwen4/math_code_eval.sh 1`。[启动脚本](../../scripts/hope/qwen4/math_code_eval.sh)使用指定 BF16 权重和单机 8 张 A800 80GB，两个独立 TP4 副本。[评测脚本](../../scripts/analysis/qwen4_eval.py)在临时目录中将架构和模型类型映射到 vLLM 0.29 的 Qwen4Exp 实现，直接读取原权重，未改模型文件。未与新版原生实现做逐 token 一致性验证。

使用模型自带分词器，reasoning_effort 为 high，temperature 1、top_p 0.95、top_k 20。AIME 和 LiveCodeBench 上限 32,768 token，CodeContests 上限 16,384。按控制 token 切出思考结束后的最终答案，未闭合计零分。AIME 使用 [Math-Verify](../../verl/utils/reward_score/math_verify.py)，代码题使用[仓库单轮判题器](../../examples/codecontests/livecodebench_reward.py)，不调用公开测试工具。

逐题分数见[副本 0](../../output/qwen4_math_code_psxb101xrw45n801/scores_0.jsonl)和[副本 1](../../output/qwen4_math_code_psxb101xrw45n801/scores_1.jsonl)。同目录的 `answers_*.jsonl` 保存最终答案，按 `key` 关联。两个副本退出时 vLLM 均报告清理超时，已核对全部 521 条答案与分数、题号一致。
