# Code 与 Math 的 300 步对照

2026-12-18。12 月 15 日的 [Code 原生 GRPO](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/log_rank0.log#L113594) 与 [GRPO + R3](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/log_rank0.log#L123103) 均完成 300 步和 30 轮验证，任务状态均为 succeeded。两次作业结束时都有 DataLoader worker 退出报错，训练和验证记录齐全。本文更新[第 139 步时的判断](2026-12-17-code-math-stability.md)。

**R3 在这组 Code 实验保持了验证表现，也经历了偏差放大。** 原生组在第 133 步起出现持续的 logprob 偏差放大，约第 180 步后验证中未结束思考的回答明显增多。R3 在第 215 步也出现偏差尖峰，但持续较短，验证未闭合率保持较低。Math 的掉分更多发生在能结束思考的回答上。两种任务的失败表现不同。

![两组训练和验证指标](2026-12-18-code-stability.png)

上排每 10 步评估一次，中下排每 10 步汇总一次。阴影为早期 60、70、80、90、100 步和最后 260、270、280、290、300 步。橙色为原生，蓝色为 R3。虚线 0.03 用于描述偏差的持续时间。

## 验证差距有多大

同一模型 Qwen3.5-35B-A3B、Muon、学习率 1e−6、每步 16 题 × 16 条、两次本地更新换权。两组 Code 均预取 10 批、关闭 old logprob 预计算，过滤上限均为 16 题。比较[原生验证](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/val_data/)和 [R3 验证](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/val_data/)，按 input 对齐固定的 175 题，每题每轮 4 条。pass@1 取原始 acc 均值，pass@4 先按每题每轮取最大值，再平均。所有 42,000 条回答的 pass@1 按步与日志一致。

| LiveCodeBench v6 | 原生 pass@1 | R3 pass@1 | 原生 pass@4 | R3 pass@4 |
|---|---:|---:|---:|---:|
| 第 60–100 步 | 67.63% | 68.43% | 80.80% | 80.46% |
| 第 170–210 步 | 64.49% | 66.74% | 76.23% | 78.06% |
| 第 260–300 步 | 63.37% | 69.23% | 74.63% | 79.20% |
| 仅第 300 步 | 65.57% | 70.43% | 78.29% | 81.14% |

末五轮 R3 比原生 pass@1 高 5.86 个百分点，按题配对 bootstrap 的 95% 区间为 [4.17, 7.63]，pass@4 高 4.57 个百分点，区间 [2.51, 6.74]。按每题 20 条累计答对数，R3 多答对的题有 66 道，少答对 12 道，持平 97 道。与早期相比，原生 pass@1 变化 −4.26 个百分点 [−6.57, −2.03]，R3 变化 +0.80 [−0.63, +2.29]。两者变化之差 +5.06 [3.09, 7.17]。NumPy default_rng(42)，固定题目排序，每次有放回取 175 题，20,000 次，保留每题全部轮次。区间只含题目抽样不确定性。比较按步对齐，两组累计 timing_s/step 分别约 33.4、39.1 小时，计算预算不同。

## 哪些回答丢分

第 260–300 步每组 3,500 条。按是否有闭合标签、最后一次闭合后能否提取完整 Python 代码块、实际 acc 互斥分类。参见[评分入口](../../examples/codecontests/livecodebench_reward.py#L58)和[提取逻辑](../../examples/codecontests/local_scoring.py#L23)。

| 类别 | 原生 | R3 |
|---|---:|---:|
| 未出现 `</think>` | 411 | 133 |
| 已闭合，未提取到代码 | 51 | 19 |
| 提取到代码，未通过 | 820 | 925 |
| 通过 | 2,218 | 2,423 |

未闭合回答全部零分。原生 411 条中 382 条超过 10 万字符，251 条末尾 2,000 字符内的 1,969 个连续 32 字符片段中，不同片段少于 985 个，提示长尾重复。这个启发式统计也可能计入重复的代码，字符数无法确认是否触及 token 上限。训练平均回复缩短和验证部分回答过长可以同时发生。全程验证输出未见 `<tool_call>`。

- 63 道原生未闭合次数更多的题贡献了 163/205 条净答对差。对每道题只算闭合样本正确率再按 175 题等权，原生 65.07%，R3 70.16%。两组均从未出现未闭合的 107 题中分别为 89.30%、91.03%。条件筛选会改变样本组成，不能把额外未闭合数直接换算为可恢复分数。
- 按两组早期合并的 40 次尝试分层。正确率落在 [25%, 75%) 的 32 题上，原生从 337/640 降到 232/640，R3 从 350/640 到 349/640。这 32 题贡献了 117/205 条末期净差。分层是事后描述。
- 同期 [Math 原生](../../output/1212_215552_math_grpo_muon_64bs_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1wg29xru396rfe/val_data/)与 [Math R3](../../output/1212_215734_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psxb5orxrw45n801/val_data/) 的 AIME 90 题 × 8 条 × 5 轮，pass@1 分别为 84.22%、79.08%，未闭合分别为 1.22%、1.69%。早期 pass@1 为 86.42%、87.58%。Math R3 后期闭合前平均字符数从 31,743 降至 19,734。不能把 Code 的未闭合现象直接外推给 Math。

## S 和 H 能解释到哪里

在第二个本地批次抽样的同一批 token 上，H 是本轮更新前严格回放 rollout 路由的 logprob 减采样 logprob，S 是固定该路由后第一次更新产生的 logprob 变化。H 包含后端误差。按 [V1 交叉项](../../verl/trainer/ppo/logprob_decomposition.py#L139)合并 `r3_logprob/local_step/1/cross/` 的原始和，H RMS = √(ΣH² / N)，G = (ΣS² + 2ΣSH) / ΣH²。G 表示这次更新后相对采样分数的均方差变化。这里统一用抽样 1/8 的口径，昨天报告的全量旧版与跨版 token 指标另计。熵和滞后逐步等权。

| 路由与步骤 | H RMS | cos(S,H) | G | 熵 | 轨迹末版平均滞后 |
|---|---:|---:|---:|---:|---:|
| [原生 131–200](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/log_rank0.log#L77745) | 0.0382 | −0.022 | +10.31% | 0.351 | 6.54 |
| [R3 131–200](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/log_rank0.log#L84899) | 0.0242 | −0.239 | +1.48% | 0.511 | 3.22 |
| [原生 201–250](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/log_rank0.log#L95659) | 0.0276 | −0.097 | +9.56% | 0.163 | 5.81 |
| [R3 201–250](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/log_rank0.log#L103679) | 0.0303 | −0.142 | +5.96% | 0.463 | 3.46 |
| 原生 251–300 | 0.0253 | −0.182 | +5.75% | 0.155 | 4.82 |
| R3 251–300 | 0.0274 | −0.176 | +5.34% | 0.412 | 2.88 |

原生第 131–200 步有 60/70 步 H RMS 超过 0.03，最长连续 27 步，峰值在[第 194 步](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/log_rank0.log#L75710)。R3 第 201–250 步有 18/50 步超过，最长连续 7 步，峰值在[第 236 步](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/log_rank0.log#L98794)，6 步 ΣSH 为正。末 50 步两组 G 很接近，熵和验证仍明显分开。G 描述局部变化，无法单独判定模型能力是否恢复。

[12 月 12 日预取 3 批的原生](../../output/1212_121748_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxap7cxrw45n801/log_rank0.log#L132325)与 [R3](../../output/1212_122017_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psx1v6amxru4vuomj/log_rank0.log#L143966) 末五轮 pass@1 为 67.26%、68.86%，同期熵 0.432、0.488。预取 10 批时主要变化出现在原生组。实际轨迹滞后、生成速度、入训数据和各次采样都不同，未分离路由与调度的因果作用。

## 有效组与奖励方向

按 [原生训练样本](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/rollout_data/)和 [R3 训练样本](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/rollout_data/) 的 uid 去掉末两段，每题 16 条，score 不全相同计为有效。第 260–300 步，原生 622/656、R3 565/656 组有效，至少一次工具调用占 88.53%、51.53%，训练最后一轮思考格式合规率 98.94%、99.67%。训练为多轮，验证为单轮。原生在第 120–139 步工具调用率仅 2.17%，大幅增加晚于首次偏差放大。较多有效组或较高训练合规率均不能保证单轮验证表现。

用 [SnapshotReader](../../scripts/analysis/math_advantage_snapshots.py) 读取两组第 80–300 步每 20 步的 [原生](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/checkpoint/)和 [R3](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/checkpoint/) 队列快照，共 24 个保存点、6,144 条回答。逐条核对 uid、score 和组内标准化优势。每题计算 16 条回答的 A × mean(H) 的均值，按 response_mask 取有效 token，A 为该条优势。原生用 r3_old_replay_log_probs 作为固定路由 old，R3 用 old_log_probs。下表给出该均值为正的有效题数。

| 保存步 | 原生 | R3 |
|---|---:|---:|
| 80、100、120 | 32/48 | 26/48 |
| 140、160、180、200 | 33/64 | 28/54 |
| 220、240、260 | 24/48 | 24/43 |
| 280、300 | 16/31 | 17/26 |

原生主要异常期没有出现多数题持续奖励历史偏移方向的明显证据。两组快照的 log_probs 对齐回答后与 old_log_probs 一致，日志没有逐条记录 advantage 与 S 的对应关系。上述结果只检验 A 与 H，无法从聚合 ΣSH 恢复按优势分组的 S 与 H。保存步与周期验证同相，未覆盖每个峰值。
