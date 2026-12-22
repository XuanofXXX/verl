# Math 的陈旧样本与 GRPO 优势

2026 年 12 月 16 日。复核 Qwen3.5-35B-A3B、Muon、32K 四次异步训练。每次取 20 到 300 步、间隔 20 步的 15 个 TransferQueue 快照。每步 16 题，每题 16 条回答，共 960 题组、15,360 条回答。

**R3 在第 220 步出现短暂的正向关联，后四个保存步没有持续。R2 和 R2.5 后期的关联更强，但对概率变化的度量方式很敏感。** 用高 $P_g$ 判断一题已经学够并据此降权，现有证据还不够。

## 如何读数

取实际训练使用的 old，而非额外的严格回放。$h_{it}=\log p_{old}-\log p_{rollout}$，两项都取生成前缀和实际生成 token。对有效 token 取平均，记为 $d_i$。组内按回答等权计算

$$
P_g=\operatorname{mean}_{i\in g} A_i d_i,\qquad
Q_g=\operatorname{mean}_{i\in g} A_i\operatorname{mean}_t(\exp(h_{it})-1).
$$

$P_g$ 为正表示高奖励回答相对低奖励回答的平均 logprob 变化更有利。两者可以同时下降。$Q_g-P_g$ 恰好是优势加权的 $\exp(h)-1-h$，这个非负的逐 token 项经带符号的优势加权后可以变号。$Q_g$ 也可能受极端概率比影响。二者都不直接估计梯度、验证收益或完整词表 KL。

[全部结果和各步明细](2026-12-16-math-advantage-staleness.csv)中，$P_g$、$Q_g$、各类有符号均值和区间均放大 $10^6$ 倍，RMS 保留原值。下表仅对组内至少有一条优势非零的完整题组等权。前期取 20–180，后期取 240、260、280、300，单列 200、220 过渡期。

| 方法 | 前期 $P_g$ | 后期活跃组 | 后期 $P_g$ | 中位数 | 正值组 | 后期 $Q_g$ | 同批严格回放 $P_g$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生 | 0.21 | 18/64 | 16.31 | 22.35 | 11/18 | 11.01 | 19.12 |
| R2 | −3.78 | 39/64 | 338.62 | 159.61 | 31/39 | 39.87 | 308.23 |
| R2.5 | 9.85 | 57/64 | 360.07 | 193.70 | 38/57 | −67.32 | 278.32 |
| R3 | 3.19 | 52/64 | −6.25 | −6.59 | 24/52 | −13.24 | −6.25 |

- **R3** 第 220 步 5/6 组为正，均值 87.70。之后四个保存步依次为 15.19、−18.64、−14.54、−10.68。全程组均末版滞后至少 5 版的 18 个活跃组均值 25.12，去掉第 220 步只剩 14 组，均值 −1.06。
- **R2、R2.5** 后四个保存步的 $P_g$ 均为正。对每题的正负优势回答分别平均 $d_i$，再按题等权，R2 为 −3218 与 −4213，R2.5 为 −2768 与 −3800。负优势回答下降更多。R2.5 去掉第 300 步仍有 $P_g=265.47$、$Q_g=-100.79$。在相同回答上将 old 改成严格回放，两组的 $P_g$ 仍大，无法用本次评分路径独立解释。
- **按 token 汇总会受长度影响**。原生前期的 token 平均 $Ah$ 为 20.93，其中 20.13 来自组内共同漂移与长度的关系，即 $\sum_g \bar d_g\sum_{i\in g}L_iA_i/\sum_i L_i$。$\bar d_g$ 对回答等权，$L_i$ 是有效 token 数。减掉这一项仍按 token 加权，与回答等权的 $P_g$ 有区别。

## 滞后与策略差异

| 方法 | 全部保存步末版 / 首版滞后 | 后期末版滞后 | 前期 → 后期实际路径 $h$ RMS | 组均末版滞后和 $P_g$ 的 Pearson 相关，全程 / 后期 |
| --- | ---: | ---: | ---: | ---: |
| 原生 | 2.57 / 5.13 | 2.37 | 0.0351 → 0.0364 | −0.087 / −0.090 |
| R2 | 6.80 / 7.51 | 7.90 | 0.0361 → 0.0742 | 0.330 / 0.125 |
| R2.5 | 8.22 / 8.48 | 9.06 | 0.0307 → 0.0757 | 0.227 / 0.132 |
| R3 | 2.68 / 5.54 | 4.23 | 0.0201 → 0.0217 | 0.022 / −0.083 |

滞后按消费步减一，再减轨迹最后或最早的生成版本。滞后和 RMS 使用全批，相关只取活跃组。R2.5 后期 240、260、280 步的组均末版滞后都为 9，缺少同阶段的低滞后对照。原生和 R3 的保存步与定期验证同相，末版滞后低于第 11–300 步全量日志均值 3.75、3.81。勿将保存步当作随机抽样。四组独立采样，版本滞后、长度、题目难度、数值后端和路由均可能影响结果。

CSV 的 lo、hi 用有活跃组的保存步为单位重采样 10,000 次，取均值的 2.5% 和 97.5% 分位数，仅作描述，不覆盖时间相关和种子变化。pos_group_h、neg_group_h 对题等权，pos_h、neg_h 对回答等权。lag_pg 是组均末版滞后与 $P_g$ 的相关。lt2、2_to_lt5、ge5 按组均末版滞后分桶。

## V1 记录与局限

[Trainer](../../verl/trainer/ppo/v1/trainer_base.py) 在 GRPO 计算优势之后复用已取回的 old、rollout、有效掩码和版本。跳过 bypass 和缺少分数的批次。[会话统计](../../verl/trainer/ppo/v1/advantage_staleness.py) 排除补行，合并同一会话多个输出，跨本地批次汇总再取分位数。无需额外模型前向，未改变训练权重或 loss。

- `adv_staleness/active/` 记录有效组数、mean_pg、p10/p50/p90、正负占比和 mean_ratio_pg。概率比溢出的组不进入后者，分母见 finite_ratio_groups。线上指标均为原值。
- `adv_staleness/lag/` 按上述三档汇总。另看 `positive/`、`negative/` 下的 mean_h、mean_length，以及 `token/` 下的 mean_ah、common_h、centered_ah。
- 开启已有的 [Actor 分解](../../verl/trainer/ppo/logprob_decomposition.py) 时，`r3_logprob/direction/` 按每个真实输出行的平均 $Ah$ 正负分组，统计 $A(\log p_{new}-\log p_{old})$ 的行内均值，再按行等权汇总 mean_update、aligned_fraction 和 rows。零历史值和无效值跳过。使用实际路径的所有有效行，复用训练分数，将优势取到 CPU，跨 DP 只汇总标量。多次本地更新时可看 `adv_staleness/local_step/1/direction/`。
- 这里 new 是本次优化前的权重。第二个本地批次能看到第一次更新在第二批回答上的变化，不能测出某条样本对自身反传之后的影响。历史快照缺少匹配的更新后逐 token 打分。验证重复强化还需同批更新前后打分和新鲜 rollout 对照。

## 证据和复现

输入为[原生](../../output/1212_215552_math_grpo_muon_64bs_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1wg29xru396rfe/checkpoint/)、[R2](../../output/1213_183339_math_grpo_muon_64bs_r2_qwen35_35b_a3b_grpo_R2.5_m0.0_locktruea2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1wdqtxru4vuomj/checkpoint/)、[R2.5](../../output/1212_215509_math_grpo_muon_64bs_r2.5_qwen35_35b_a3b_grpo_R2.5_m0.01_lockfalsea2r2_cp4ep8_pl4rl32_ut0.9_g32_psxb5nzxrw45n801/checkpoint/)、[R3](../../output/1212_215734_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psxb5orxrw45n801/checkpoint/)的 TransferQueue。R2 使用 margin 0、lock_old=true，R2.5 使用 0.01、false。全部 60 批从 rm_scores 复算 GRPO 优势并核对。59 批另核对 rollout JSONL 的 UID 与得分，第 300 步 R2.5 缺 JSONL 和完整训练指标。其余 59 批对日志复核，末版平均滞后完全相同，token 平均优势最大绝对差小于 $8\times10^{-8}$，固定回放的异步 RMS 差小于 $3\times10^{-9}$。

仅在可信的上述快照上运行，读取器依赖 Python 3.12 和这批作业的序列化布局。缓存仅保留逐回答标量。

```bash
cache=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/analysis/math_advantage_snapshots.py \
  --cache "$cache" output/1212_215552* output/1213_183339* output/1212_215509* output/1212_215734*
.venv/bin/python scripts/analysis/math_advantage_summary.py "$cache" "$cache/summary.csv"
```
