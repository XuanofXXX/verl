# R3 改变了哪些策略更新？

2026-12-08。本文包含一次已有训练日志的配对试算、相关工作和一个待验证的研究设计。V1 的实际权重时点与字段定义见[分解说明](../advance/r3_logprob_decomposition_zh.md)。

## 论文问题

在异步 MoE GRPO 中，即使 replay 让采样 token 的 log prob 更接近 rollout，也可能很少改变有效更新。可以把这一差别变成可检验的问题。固定同一批生成前缀和同一对 old/new 权重，分别测量 replay 对 **old/rollout 的重要性权重**和 **new/old 的 PPO 更新**的影响。再检验这两种影响能否解释实际梯度变化，或者帮助判断何时值得开启 replay。

## 已有工作划出的边界

| 工作 | 已经回答的问题 | 设计中的对照或限制 |
| --- | --- | --- |
| [R3 原论文](https://proceedings.mlr.press/v306/ma26aw.html)与 [Qwen 对 R2/R3 的分析，§3](https://arxiv.org/html/2512.01374v1#S3) | 比较 replay 前后的策略差异，写出了含专家路径的 old/rollout 与 new/old 比值 | 三项望远镜求和与两个比值本身不宜作为首创贡献 |
| [Beyond Routing Flips，§3、§5、§6](https://arxiv.org/html/2612.02954v1) | 研究路径与时间分解、带符号的 PPO clipping、配对梯度和在线结果。在线实验冻结了 experts | 需要检验真实路由 replay、移动的 old/new 权重及共同训练的 experts。只画 clipping 或 entropy 曲线很难建立区别 |
| [CoreWeave 的 GLM 路由 replay 案例](https://github.com/coreweave/inference-cookbook/blob/main/training/case-studies/rollout-routing-replay/README.md) | 固定模型的 187,257 个响应 token 中，trainer/rollout 比值越出 [0.5, 2] 的从 857 个降至 1 个 | 单独报告 replay 降低 TIS/IcePop 的越界数已有直接先例。其区间也不能拿来替代本仓库脚本的阈值 |
| [PR²](https://arxiv.org/html/2606.00395v1) 与 [Router Drift Control](https://arxiv.org/html/2610.21682v1) | 研究旧路由随更新失效，以及异步时原生路由、专家梯度和按路由分歧筛选样本 | 将路由分歧率与版本差作为廉价基线，检查同一标量梯度系数背后的专家选择是否不同 |
| [训练–推理偏差的来源，§4.2](https://arxiv.org/html/2610.40945v1#S4.SS2) 与 [Score Centering，§4](https://arxiv.org/html/2609.20807v1#S4) | 前者用实际生成时的权重分离数值差与版本差。后者用采样分布的期望 score 修正梯度 | sync-cycle 的 old 权重未必是生成版本。仅保存采中 token 的 log prob 也无法恢复 score centering |

## 五个分数，两处更新

对每个有效响应 token 固定前缀、token ID、温度、mask 与 advantage。表中记号均为该 token 的自然对数概率。replay 复用记录到的专家选择，各权重版本仍使用各自的 router 分数。

| 评分模型 | 原生路由 | rollout 路由 |
| --- | --- | --- |
| new trainer | a | b |
| old trainer，更新前锚点 | u | c |
| 生成它的 sampler | — | d |

已有分解为 R = a−b、S = b−c、H = c−d，故 D = a−d = R+S+H。建议额外联合使用以下量。

| 量 | native | replay | 检验的问题 |
| --- | --- | --- | --- |
| log(old/rollout) | u−d | c−d | TIS 的权重是否触顶，IcePop 是否丢弃该 token？ |
| log(new/old) | a−u，即用户提出的 log e | b−c | 对实际 advantage 符号和配置，PPO 是否还给该 token 更新信号？ |

**I = (a−u)−(b−c) = (a−b)−(u−c)**。它给出改用 replay 后，log PPO 比值在这个 token 上相差多少。I 接近 0 时，即使 a−b 很大，old/new 也可能同向变化，使 PPO 比值基本不动。先看 I 在相同权重重复前向的数值波动之上是否可辨，再按响应长度、版本差和距 PPO 阈值的距离分层。两次 native 前向的专家可以不同，I 的含义是更换路由规则前后更新幅度的差，不能单独解释为某个专家的纯因果效应。

两个比值共享 old 分数。native 切到 replay 时，第一项的 log 比值改变量是 c−u，第二项是 (b−a)−(c−u)。如果 a 与 b 几乎相等，两个改变量可以一正一负且大小接近。总比值几乎不变，TIS 封顶、IcePop 屏蔽及 PPO clip 却分别在乘法前生效。这给出一个仅看总 KL 或总比值容易漏掉的具体情形。

举一个构造例子。取正 advantage、PPO 上界 1.2，TIS 上界 2。某 token 的两个原始概率比从 native 的 (1, 1) 变为 replay 的 (0.8, 1.25)。两次 new/rollout 都恰好为 1，TIS 也均未封顶。native 下该 token 有非零 PPO surrogate 梯度，replay 下因 1.25 超过上界而梯度为零。这是可以用日志查找的情形，未声称它在当前运行中出现。反过来，当两处均未截断时，对普通 PPO surrogate 而言，乘在 score gradient 前的系数正比于两个比值的乘积。此时仅凭比值在两处重新分配，也不会改变该系数。

对 TIS/IcePop，离线分别替换这两处比值，在同一个 token 上计算四种组合。令 h 为 log(old/rollout)、p 为 log(new/old)，用配置中的 w(h) 和真实 PPO surrogate（含 advantage 符号、上下界、dual clip 和 reduction）计算 **C(h,p) = w(h) ∂ℓ_PPO(p,A)/∂p**。主报告给出屏蔽→恢复、保留→屏蔽的两个比例，以及归一化的系数变化 Σ|C_replay−C_native| / Σ|C_native|。单处替换用于定位变化落在哪一步。权重未触顶也可连续改变 C，因此越界数与系数变化应一起报告。显式区分 advantage 为 0 的样本，分母为 0 时记为缺失。

C 只表示乘在采中 token 的 score gradient 前的标量。replay 还会改变专家选择和参数 Jacobian。对一小批固定样本，分别反传 native 与 replay，报告 router、experts、共享层的梯度余弦与相对范数。若要报告 Muon 参数更新，须使用相同优化器状态。score centering 单列实验，在可取得 sampler top-k 分布的相同前缀上比较带与不带校正项的真实梯度。五个采中分数对它只提供背景诊断。

## 用现有日志已经能测到什么

[Qwen3.5-35B-A3B、Math GRPO、Muon、R3、BS64 的 rank-0 日志](../../output/1207_030613_math_grpo_muon_R3_64bs_qwen35_35b_a3b_grpo_R3a2r2_cp2ep8_pl4rl20_ut0.9_g32_psx4wzexrw45n801/log_rank0.log)。截取带有 `r3_logprob/cross/sum_r2` 的 TaskRunnerV1 全局 step 1–70，每步一条。在相同有效 token 上比较 D = a−d 与 b−d = S+H，按 token 汇总平方和后开根号。共 112,235,980 次 token 观测，invalid 为 0。重复参与优化的 token 不是独立样本。

| 全局 step | token 观测数 | native RMS，nat | replay RMS，nat | 平方误差相对下降 |
| --- | ---: | ---: | ---: | ---: |
| 1–10 | 15,172,508 | 0.033502 | 0.017509 | 72.69% |
| 61–70 | 17,902,817 | 0.036582 | 0.018373 | 74.78% |
| 1–70 | 112,235,980 | 0.034303 | 0.017612 | **73.64%** |

复算只需各步的 `r3_logprob/cross` 聚合量。在所选 step 先分别求和，再计算

~~~text
N         = Σ n_tokens
native_ss = Σ sum_total2
replay_ss = Σ (sum_s2 + sum_h2 + 2 * sum_sh)
gain      = (native_ss - replay_ss) / N
eta       = 1 - replay_ss / native_ss
check     = Σ (sum_r2 + 2 * sum_rs + 2 * sum_rh) / N
~~~

本例 gain = 0.00086654 nat²，与 check 一致，70 个 step 的 gain 都为正。平均 gain 约为 E[R²] 的 89.75%，表明忽略交叉项会高估这次 replay 带来的改善。73.64% 是同一条已启用 R3 的训练轨迹上相对 rollout 的配对平方误差降幅。它不能给出不开 R3 时的 reward、真实梯度、每个 token 的 clip 状态，也不能识别「多少训练不稳定由路由造成」。

## 原生 TIS 的配对结果

补充观测来自 Qwen3.5 Math Muon 64BS 原生 TIS 作业 [step 1](../../output/1208_013425_math_grpo_muon_64bs_tis_qwen35_35b_a3b_grpoa2r2_cp2ep8_pl4rl20_ut0.9_g32_psx1rcnzxru396rfe/log_rank0.log#L3757) 至 [step 47](../../output/1208_013425_math_grpo_muon_64bs_tis_qwen35_35b_a3b_grpoa2r2_cp2ep8_pl4rl20_ut0.9_g32_psx1rcnzxru396rfe/log_rank0.log#L17383)。训练实际走 native。逐步合并 [token_flip 原始和](../advance/r3_logprob_decomposition_zh.md)，有效且非零优势的 token 观测共 521,543,324 次，invalid 为 0。

| step | 假设 replay 后恢复 | 假设 replay 后归零 | 系数相对 L1 变化 | I 的 RMS |
| --- | ---: | ---: | ---: | ---: |
| 1–10 | 0.04261% | 0.000156% | 1.106% | 0.02466 |
| 38–47 | 0.04771% | 0.000189% | 1.032% | 0.02489 |
| 1–47 | 0.04352% | 0.000172% | 1.075% | 0.02455 |

47 步中每一步恢复数都更多，累计 226,967 次恢复、896 次归零。按上文 cross 平方和复算，**同一作业**的抽样 log prob 平方误差下降 72.95%。cross 包含抽中行里的零优势 token，token_flip 使用全批非零优势 token，两者不可相除。建议后续在共同子集上重算。也不能直接拿 actor/pg_clipfrac 作分母推算恢复率。

一个值得先做的实验是固定同批数据，交换 PPO 系数 C 与求导所走的路径。记 g(X,Y) = Σ C_X ∇log p_Y，X、Y 各取 native 或 replay，使用相同 loss reduction。四格都只计算策略项，C 要 detach。比较梯度及同一 Muon 状态下的参数步长、夹角。只有确定哪一项能改善留出集表现后，才有依据保留对应的额外前向。混合格是有偏的候选更新，不保证对应任一原目标。

低成本的另一个假设是少数恢复 token 承载重要学习信号。先按正负 advantage、生成熵和版本差分别统计恢复的 |C|、受影响的 response 比例，以及恢复位置在序列中的分布。若有集中现象，比较仅恢复、随机等量放宽、同幅度全局放宽 clip 和原始 TIS。保护原生的重要性权重上限与负优势 dual clip。恢复的 token 也可能是原本应该被截断的，因此需要独立验证。

## 按预算推进与停止条件

1. **先用不带 R3 的原生训练做只读打点。** 在已有五个分数的 native 诊断路径，用同一 mask 累计 I、两个方向的越界数和 C 的差。直接沿用已经做完的前向，不把 shadow 分数送入 loss。四分数的旧日志无法事后补出 token 级联合统计。诊断前向本身有开销，可以按固定种子抽完整 prompt 组或会话做试点，在 old 权重变化前取其锚点，在 new 权重时点评分同一批。先测抽样比例变化对估计和 tokens/s 的影响。
2. **验证指标确实解释更新。** 用固定 checkpoint 做配对 backward，报告分模块梯度差。用留出的 checkpoint 或 run 比较总 KL、age、路由分歧率与新指标的预测力。置信区间按 prompt 组或连续训练块估计，跨训练结论用独立 seed。避免用参与计算 C 的输入来「预测」同批 C，再把它当外部验证。
3. **最后验证使用价值。** 从同一模型和优化器状态出发做配对短程 R3 on/off，预先固定验证集、版本差分层和训练预算，报告等生成 token 下的验证正确率与实际 GPU 小时。低/高版本差都要有，避免只挑 reward 低谷。如果指标能跨 seed 预测 replay 收益，再考虑条件性 replay。若 I 落在重复前向的噪声内、两处越界和 C 的变化都极小，则主张应收窄到「replay 改善分数一致性」。若 C 很小而专家梯度明显改变，则后续应研究梯度落在哪些专家上。

附加控制只在需要解释 H 时引入。在少量可确认生成版本的样本上，用该版 trainer 权重、相同采样口径与实际 rollout 路由重算 g，将 H = (c−g)+(g−d) 分开。混合版本或跨版本复用 KV 时需要 token 级版本与前缀信息，否则保留「old-replay 相对 rollout 的残差」这个名称。统计不能自行识别真实生成权重、采样后处理或 kernel 误差。
