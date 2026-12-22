# Code 原生 GRPO 和 Math R3 的稳定性复核

2026-12-17，按共享盘已完成的日志截取。两种路由都用 GRPO。12 月 15 日 Code 原生组取到第 199 步，R3 取到第 139 步，最后一次完整验证分别是第 190、130 步。这里只能比较到第 139 步的训练，无法据此判断 R3 的长跑结果。

## 偏差从哪里来

六组都是 Qwen3.5-35B-A3B、Muon、学习率 1e−6、每步 16 题 × 16 条、每 8 题更新一次、两次更新换权。按启动日志，Code 用 40K 多轮训练、关闭 old logprob 预计算，Math 用 32K 单轮训练、开启预计算。12 月 15 日两组 Code 的判题并发均为 96。

按[分解实现](../../verl/trainer/ppo/logprob_decomposition.py#L441)，H 是本轮首次更新前按采样专家重新计算的 logprob 减去 rollout logprob，包含跨版本变化及后端误差。表中 H 取 `r3_logprob/async_stale_system_diff/token` 的旧版和跨版轨迹，按 count 加权合并每步 RMS 的平方再开方。其余列逐步等权，熵为 [old 前向的 actor/entropy](../../verl/trainer/ppo/v1/trainer_base.py#L2033)。滞后按轨迹最早和最后版本分别计算。

| 任务、预取、路由 | 步数 | 首版 / 末版滞后 | H RMS | 熵 | 平均回复 token |
|---|---:|---:|---:|---:|---:|
| [Code 10 原生](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/log_rank0.log#L55083) | 91–130 | 8.61 / 6.78 | 0.02561 | 0.466 | 25,828 |
| [Code 10 原生](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/log_rank0.log#L57869) | 131–139 | 8.45 / 6.63 | 0.03395 | 0.452 | 22,409 |
| [Code 10 原生](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/log_rank0.log#L76875) | 180–199 | 7.85 / 5.95 | 0.04818 | 0.271 | 10,934 |
| [Code 10 R3](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/log_rank0.log#L58975) | 91–130 | 7.43 / 3.52 | 0.02445 | 0.526 | 28,128 |
| [Code 10 R3](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/log_rank0.log#L61110) | 131–139 | 7.42 / 3.69 | 0.02471 | 0.533 | 25,921 |
| [Code 3 原生](../../output/1212_121748_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxap7cxrw45n801/log_rank0.log#L83210) | 180–199 | 1.82 / 0.94 | 0.02180 | 0.476 | 22,230 |
| [Code 3 R3](../../output/1212_122017_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psx1v6amxru4vuomj/log_rank0.log#L91729) | 180–199 | 1.80 / 0.74 | 0.02237 | 0.510 | 22,545 |
| [Math 10 原生](../../output/1212_215552_math_grpo_muon_64bs_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1wg29xru396rfe/log_rank0.log#L37700) | 214–222 | 6.03 / 4.07 | 0.01990 | 0.350 | 13,226 |
| [Math 10 R3](../../output/1212_215734_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psxb5orxrw45n801/log_rank0.log#L36493) | 214–222 | 6.51 / 4.98 | 0.04784 | 0.304 | 10,745 |
| [Math 10 R3](../../output/1212_215734_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psxb5orxrw45n801/log_rank0.log#L45732) | 225–299 | 6.38 / 4.59 | 0.02189 | 0.244 | 8,324 |

12 月 15 日 Code 原生在[第 133 步](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/log_rank0.log#L56016)开始超过 0.03，第 131–199 步有 64/69 步超过，0.03 为事后描述值。第 91–130 → 180–199 步，grad norm 从 0.123 升到 0.207。版本数下降而 H 上升，同样的版本间隔可以对应很不同的策略偏差。

为区分路由与参数变化，再看第二个本地批次上的抽样 token。令 S 为固定 rollout 路由的首次更新前后 logprob 变化，R 为当时实际训练路径减严格回放，训练对 rollout 的总差为 R + S + H。按 [local_step/1/cross 的平方和与交叉项](../../verl/trainer/ppo/logprob_decomposition.py#L139) 分别除以窗口总 token 数。Code 原生第 91–130 → 180–199 步，total RMS 从 0.04546 升到 0.06913，总均方增量中 H² 占 54.7%，R² 占 21.4%，S² 占 1.4%，其余为交叉项。这里的 H 只用同一批抽样 token。以上是代数分解，不能解释为因果贡献。

在同一批抽样 token 上，ΣSH / √(ΣS² ΣH²) 为正说明首次本地更新在已有分数差方向上有正投影。Code 原生上述两段由 −0.211 变为 +0.068，后段有 11/20 步为正。Code R3 第 131–139 步为 −0.241。12 月 12 日两组 Code 各 300 步均未出现正值。Math R3 第 214–222 步为 +0.169，8/9 步为正，第 225–299 步回到 −0.196，熵与 AIME 分数却没有恢复。该投影不能代表梯度方向或验证收益。

## 训练行为与验证结果

- 按 [Code 原生训练记录](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/rollout_data/) 每段 5,120 条统计，第 120–139、141–160、180–199 步有工具调用的比例为 2.17%、7.95%、66.84%，缺少最终代码的比例为 1.84%、1.60%、15.84%。工具使用激增晚于偏差上升。[预取 3 批的原生组](../../output/1212_121748_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxap7cxrw45n801/rollout_data/) 第 281–300 步也有 54.75% 调用工具，H 仅 0.02110。仅凭工具调用率不能判定失稳。
- 逐步按 uid 去掉末两段分组，每组 16 条，用 score 不全相同识别有非零优势的组。Code 第 120–139 步原生为 320/320，[R3](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/rollout_data/) 为 312/320。Math 第 161–180 步为 [124/320](../../output/1212_215552_math_grpo_muon_64bs_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1wg29xru396rfe/rollout_data/) 和 [138/320](../../output/1212_215734_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psxb5orxrw45n801/rollout_data/)。两个任务每步提供学习信号的题数差异很大，不能直接换算成梯度大小，也不能解释哪组先失稳。
- 对 [Code 原生](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/val_data/) 和 [R3](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/val_data/) 的 LiveCodeBench v6 按 input 配对同一批 175 题，每题每轮 4 条。按题计算 acc 均值和至少成功一次的指示量，再分别平均三轮。第 70、80、90 → 170、180、190 步，原生 pass@1 从 67.62% 降至 64.90%，pass@4 从 81.33% 降至 76.76%。按题配对重采样的变化 95% 区间分别为 [−4.71, −0.86]、[−6.86, −2.67] 个百分点。167/175 题的平均思考字符数下降，按首个 `</think>` 前的文本计。
- 共同的第 110、120、130 步，R3 与原生 pass@1 分别为 67.76%、66.24%，差值 +1.52 个百分点，95% 区间 [−0.24, +3.24]。各区间用 NumPy default_rng(42) 按题有放回抽 10,000 次，按原生前中、前后、R3 前中、两组中期之差的顺序连续取样，保留每道题所有轮次。区间只反映题目抽样，未覆盖训练种子。

## 如何区分解释

预取 10 批时，Code 原生组比 R3 消费的轨迹更旧。R3 固定专家可以消除训练路径中的重新选专家差异，无法消除版本间的策略变化。Math R3 的 [AIME 下降早于偏差尖峰](experiment_index.md)，Code 两组的有效题数、生成速度和工具使用也不同。现有作业支持异步滞后可能放大策略变化，尚不能确认数据集决定路由优劣。

可优先从 Code 原生第 120 步同权重与优化器状态做两条续跑，统一处理未消费的旧轨迹，只改变预取量 3 / 10。核对实际首末版本分布、H、熵和固定题验证，再在匹配实际滞后的条件下比较路由。若低预取也复现同样的持续偏差与缩短，单靠降低滞后就不足以解释本次差别。
