# Code 训练样本与 LiveCodeBench v6 逐题复核

2026-12-22。选取[原生](../../output/1215_191732_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx20h89xru396rfe/)、[R3](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/)、[TIS](../../output/1219_194022_code_grpo_muon_tis_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxjo8hxrw45n801/)训练第 51–100、231–280 步。按每步 uid 的组标识分组，核对每组 16 条，共 4,800 组、76,800 条。验证按输入配对，第 60–100、240–280 步各五次，每次 175 题 × 4 条，共 21,000 条。统计对象限于已入训样本及保存的验证记录。以下使用已有判题和静态代码检查，未执行模型生成的程序。

## 为什么奖励上涨未必带来更多正确代码

[V1 取组内奖励](../../verl/trainer/ppo/v1/trainer_base.py#L2140)，三组关闭奖励 KL，开启组内标准差归一化。[GRPO](../../verl/trainer/ppo/core_algos.py#L302)按 uid 减均值再除以标准差加 ε。下表以每条 score 是否高于组均值判断优势符号，未计算重要性权重、裁剪、token 数或实际梯度。反事实仅在原样本上以 acc − 0.1 × (1 − think_format_valid) 重算，不模拟重新筛题。

| 组别 | 每 800 组中全错且仅靠格式拉开分差 | 正优势中答错的条数 | 其中来自全错组 | 惩罚降至 0.1 后仍为正优势的错答数 |
|---|---:|---:|---:|---:|
| 原生早期 | 128 | 1175 / 8200 | 714 | 764 |
| 原生后期 | 63 | 976 / 7388 | 926 | 926 |
| R3 早期 | 130 | 1002 / 7998 | 599 | 646 |
| R3 后期 | 20 | 297 / 7314 | 297 | 297 |
| TIS 早期 | 137 | 1002 / 7803 | 558 | 603 |
| TIS 后期 | 49 | 771 / 8200 | 683 | 683 |

[TIS 第 231 步 Nim 2，第 17–32 行](../../output/1219_194022_code_grpo_muon_tis_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxjo8hxrw45n801/rollout_data/231.jsonl#L17)中 13 条答案错误、3 条缺少最终代码。7 条在第五个测试对 (10,4) 输出 LOSE，正确为 WIN。另 4 条在首个测试对 (5,4) 输出 WIN，正确为 LOSE。14 条得 0，2 条得 −1，组均值 −0.125。前 14 条均获正优势，包括第 17 行缺少最终代码的回答。全错组只要格式分差非零，缩放惩罚几乎被标准化消掉。建议优先比较按 acc 分组过滤与当前按 reward 过滤，记录过滤预算耗尽后实际保留的全错组。

[R3 第 246 步第 225 行](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/rollout_data/246.jsonl#L225)字符串题对 ac、bc 输出 acbc，两个 c 使单字母出现次数高于两个目标串。该解记录了入度却漏判两个前驱冲突。[第 227 行](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/rollout_data/246.jsonl#L227)增加入度检查并通过。该题在[第 74 步](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/rollout_data/74.jsonl#L145)通过 12/16，后期 6/16。另一个例子是[电梯 DP](../../output/1215_191803_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxe73cxrw45n801/rollout_data/258.jsonl#L225)，16 条中 12 条超时。第 225 行按起点做区间差分，输入 5000 1 5000 5000 超过 10 秒，第 226 行按终点查前缀和通过。不能把所有零分归为算法错误。

## 只在答对时区分格式的离线回放

固定上述 4,800 组，用 `acc × (0.9 + 0.1 × think_format_valid)` 替换原奖励，按新奖励是否有分差判断过滤候选。0.1 为示例，未调参。分差只取决于格式的全对组在标准化后仍可能有较大优势。

| 窗口 | 错答获正优势（原 → 新） | 保留分差的对错混合组 | 保留分差的全对组 | 全错但有分差（原 → 新） |
|---|---:|---:|---:|---:|
| 51–100 | 3,179 → 0 | 1,935 / 1,935 | 55 / 55 | 395 → 0 |
| 231–280 | 2,044 → 0 | 2,160 / 2,160 | 6 / 6 | 132 → 0 |

全错时即使过滤额度用尽，组内优势也为零，仍会占用训练槽位。结论仅适用于二元正确率且没有额外奖励或扣分的情形。未模拟补采、训练更新或验证集收益。

## 同题是否进步

按完整 input 匹配，窗口内同题所有回答取平均，再对两段都入训的题等权平均。仅代表被筛选入训的重复题。按题重采样 10,000 次，随机种子 42。

| 方法 | 题数 | 训练 reward | 实际通过率 | 变化 95% 区间（百分点） |
|---|---:|---:|---:|---:|
| 原生 | 74 | 0.379 → 0.438 | 57.90% → 45.78% | −18.45 至 −5.74 |
| R3 | 79 | 0.322 → 0.573 | 57.20% → 57.67% | −4.91 至 +6.05 |
| TIS | 75 | 0.339 → 0.637 | 56.42% → 65.13% | +4.83 至 +12.79 |

## 验证题反例与判题误差

- 字母替换题的 [TIS 第 60 步第 538 行](../../output/1219_194022_code_grpo_muon_tis_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxjo8hxrw45n801/val_data/60.jsonl#L538)与[第 280 步第 626 行](../../output/1219_194022_code_grpo_muon_tis_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxjo8hxrw45n801/val_data/280.jsonl#L626)都给每个非平凡环加一步。测试下标 32 将 qgriuwzfkd 变为 wfgweqyfbl，两个实现都算成 10。依次做 q→i、w→q、i→w、g→f、r→g、u→e、z→y、k→b、d→l 只需 9 步。i 和 q 的目标相同，能提前合并。这是下游题，训练没有直接接收这道题的反例。
- [TIS 第 280 步第 133 行](../../output/1219_194022_code_grpo_muon_tis_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxjo8hxrw45n801/val_data/280.jsonl#L133)在完整实现后又复制了题面 Python 占位块 Your code。[提取函数](../../examples/codecontests/local_scoring.py#L30)取最后一块，导致实现未被送判。未验证前一块能否通过。
- [骰子题第 301 行](../../output/1219_194022_code_grpo_muon_tis_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxjo8hxrw45n801/val_data/280.jsonl#L301)按题面容许 1e−8 误差。独立按频次内积复算 42 例，最大绝对误差小于 5e−13。按该回答保留 16 位小数，仅 15 例能通过[精确十进制比较](../../data/codecontests_livecodebench_v6/testing_util.py#L395)。
- [立方差第 57 行](../../output/1219_194022_code_grpo_muon_tis_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxjo8hxrw45n801/val_data/280.jsonl#L57)要求正整数，测试下标 41 对 27 要求输出 3 0。[插入数组第 697 行](../../output/1219_194022_code_grpo_muon_tis_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxjo8hxrw45n801/val_data/280.jsonl#L697)测试下标 16、25 的第一个插入位置分别为 3、5，违反首个位置只能为 1 的约束，参考排列也含 0。
- 这三题均在两段三组各 120 次合计尝试中零通过。剔除三题后，R3 为 69.62% → 69.56%，TIS 为 69.56% → 69.30%。另 15 道合计零通过题中，每段每方法 300 条，TIS 有闭合标签且能提取非占位 Python 块的回答从 159 条增至 260 条，R3 从 173 增至 245。这里按零通过事后选题，只描述失败形态。没有完整复判其余题目。
