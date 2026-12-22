# 2026-12-12 Math 与 Code 训练复核

优先处理 Code 草稿参与判分、Math 零优势组和验证等待。12 月 12 日五个 Qwen3.5-35B-A3B Muon GRPO 作业均使用两机 Actor、两机 rollout，共 32 卡，Actor TP1/CP4/EP8。以下按已完成的共同窗口统计，首步单独排除。使用实际命令、Hydra 展开值、V1 主日志和落盘回答。当前 Code R3、Math R2.5 入口均用 `bash <入口> --check` 复核过。没有修改训练配置或提交新作业。

## 同日后续调整

上文和下文的计时、判分与配置取自调整前的作业。后续 [Qwen3.5 Code 入口](../../scripts/hope/qwen35/run_qwen35.sh#L64) 改用[隔离 8568 的快照](../../data/codecontests_ranked_psx27o1xrw45n801_quarantine_8568/README.md)，已核对剩余 6538 行与原始文件逐行相同。普通、R2.5、R3 的 Code Muon 入口默认预投 3 批，Math 普通组默认开启 old 预计算。过滤上限仍默认跟随训练批量。

[判分变更](../../examples/codecontests/README_MULTITURN.md)跟随 thinking 开关。对两个 Code 作业中无工具调用、未闭合思考但原先判对的 1279 条训练回答和 64 条验证回答，用新判分入口离线复查，均未送入执行器，基础分均为 0。训练回答中包含下文原有正优势的 553 条。此次只验证判分，不代表新作业的实际优势分布或吞吐。跨版本比较验证成绩时需统一代码提取规则。

## 步时与验证

单位为秒，按步取均值。Math 取第 2–59 步，Code 取第 2–39 步。训练列扣除验证阻塞，含换权和保存。取样为 V1 的 `gen`，包含取齐可训练题组的等待。验证列为一次验证平均阻塞秒数，末列按窗口内实际次数摊销，仅覆盖日志计时项。触顶率仅计当步 response_length/max 等于配置上限时的 clip_ratio。

| 作业与主日志 | 取样 | old 前向及权重切换 | Actor 更新 | 换权 | 训练 | 每次验证阻塞 | 含验证每步 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Math 普通](../../output/1212_000802_math_grpo_muon_64bs_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl4rl32_ut0.9_g32_psxabt2xrw45n801/log_rank0.log#L14424) | 0.5 | 182 | 282 | 71 | 539 | 1069 | 631 |
| [Math R2.5](../../output/1212_001006_math_grpo_muon_64bs_r2.5_qwen35_35b_a3b_grpo_R2.5_m0.01_lockfalsea2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1us65xru4vuomj/log_rank0.log#L13304) | 46 | 134 | 211 | 79 | 473 | 1357 | 590 |
| [Math R3](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L16053) | 130 | 54 | 165 | 90 | 443 | 1431 | 566 |
| [Code 普通](../../output/1212_001746_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabvoxrw45n801/log_rank0.log#L17493) | 263 | 191 | 330 | 40 | 827 | 2018 | 987 |
| [Code R3](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/log_rank0.log#L21067) | 385 | 124 | 278 | 43 | 834 | 1993 | 991 |

- [V1 计时边界](../../verl/trainer/ppo/v1/trainer_base.py#L570)决定了 Math 开启重叠验证时，下一步已经包含 `testing_wait`。例如 [R3 第 10 步](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L4993)验证墙钟 1727 秒，[第 11 步](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L5098)实等 1566 秒。不能再加 `testing_wall`。Code 关闭重叠验证，需在步外加 [testing](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/log_rank0.log#L8253)。这五组验证阻塞依次占 14.6%、19.8%、21.8%、16.1%、15.9%。
- 若可减少一半中间评测，先单独试 `TEST_FREQ=20`，保留 AIME 90 题 × 8 和 LiveCodeBench 175 题 × 4。以每 20 步少等一次、训练时长和单次验证成本不变估算，节约总时间约 8%–12%。需保留每 10 步评测时，Code 可单测 `OVERLAP_VALIDATION=true`，观察下一步等待、训练取样和显存。同步验证当前已是 96+79 两批，[重叠路径会一次提交所有批次](../../verl/trainer/ppo/v1/trainer_base.py#L1260)。
- Math 普通为四机 A100，R2.5、R3 为四机 A800，Code 两组均有混卡。机器、训练样本和预计算不同，不能把表中差值归因于路由算法。12 月 11 日下午五组长跑未启用本轮的思考格式扣分，不合并比较训练质量。

## 需要核对的设置

1. [共享脚本](../../scripts/hope/qwen35/run_qwen35.sh#L181)按 8 题 × 2 次更新推导全局批量。[实际批量](../../output/1212_001006_math_grpo_muon_64bs_r2.5_qwen35_35b_a3b_grpo_R2.5_m0.01_lockfalsea2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1us65xru4vuomj/log_rank0.log#L1450)是每步 16 题，每题 16 条，共 256 条。名称中的 64bs 和 Code 脚本里 16 × 4 的注释已过时。300 步对应 4800 个入训题组、600 次局部更新。比较旧 64 题实验时按入训 token、题组和更新次数分别对齐。Math 和 Code 实际均打乱数据，Math 没按难度顺序训练。
2. [Code R3 入口](../../scripts/hope/qwen35/code_grpo_a2r2_muon_64bs_R3.sh#L13)默认 48，[共享脚本](../../scripts/hope/qwen35/run_qwen35.sh#L45)强制并发和验证批量都为 96，[启动日志](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/log_rank0.log#L1590)确认了并发值。共享脚本也强制 Math 输出上限 32K 和两任务格式扣分 1。做环境变量消融时先核实最终展开值。Math R2.5 注释写 token TIS，实际 [rollout_is=None](../../output/1212_001006_math_grpo_muon_64bs_r2.5_qwen35_35b_a3b_grpo_R2.5_m0.01_lockfalsea2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1us65xru4vuomj/log_rank0.log#L1200)，margin 0.01，lock_old 关闭。是否启用 TIS 取决于实验目标。
3. Math R3 首次 [Gloo TCPStore 在 53545 报 EADDRINUSE](../../output/1212_001204_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vmdfxru396rfe/log_rank0.log#L2007)，未完成首步。[00:29 启动的另一作业](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L2886)已正常训练。应查 CheckpointEngineWorker 端口分配和冲突重试。五个正常出步的作业均见 [CUDA 分配失败告警](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/log_rank0.log#L3892)，未见致命 OutOfMemoryError。暂不加大 Actor 单卡 16384 token 预算。告警本身无法量化回收开销。

## 奖励与样本利用

按落盘 UID 去掉末尾 session 和输出序号后分组，每组均为 16 条。此节包含首步。检查 `think_format_valid` 与回答中缺少 `</think>` 两种口径，后者更窄。[格式检查](../../verl/utils/reward_score/think_format.py#L39)识别 prompt 末尾的起始标记，[奖励循环](../../verl/experimental/reward_loop/reward_loop.py#L156)在原分上扣 1，保留原始 acc。[GRPO](../../verl/trainer/ppo/core_algos.py#L307)以组均值为基线，以下正优势为按落盘分数复算。

**Code 的思考草稿仍能得到正优势。** 两组前 39 步共 19,968 条，1,279 条未闭合却通过全部测试，扣分后为 0。其中普通组 278 条、R3 组 275 条高于组均值，均未调用工具。[R3 首步第 17 条](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/rollout_data/1.jsonl#L17)通过 38/38，组均值为 −0.875。[普通组样本](../../output/1212_001746_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabvoxrw45n801/rollout_data/1.jsonl#L173)组均值为 −0.3125。模型从 prompt 内的 `<think>` 开始，[训练提取器](../../examples/codecontests/multiturn_reward.py#L35)仅看最后一轮生成文本，可能把推理里的代码块送判。两组共 1248 个入训组中，245 组正确性全同，仅奖励因格式而不同。

- 若目标是只接受正式提交，先让判分识别 prompt 已开启思考的情况，未闭合时按无最终提交处理，在调用 checker 前截断判分流程。保留原始 pass@k，同时记录仅接受最终答案的指标。直接加大固定扣分仍会保留无效回答之间的分差。
- [LiveCodeBench 提取器](../../examples/codecontests/local_scoring.py#L22)也会读最后一个完整代码块。两组第 10、20、30 步共 4200 条，2747 条通过，其中 64 条未闭合。仅把这 64 条视为未通过，按落盘重算 pass@1 从 65.40% 降至 63.88%，pass@4 从 837/1050 降至 830/1050。属于口径敏感性分析。另有[验证样本](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/val_data/10.jsonl#L19)的 score=1、reward=0、acc=1，[写盘时同名额外字段覆盖 score](../../verl/trainer/ppo/v1/trainer_base.py#L1473)，校验格式惩罚应读 reward。训练落盘排除了该覆盖。
- Math 三组前 59 步共 45,312 条，未闭合仍答对 14 条，其中 3 条高于组均值。更大的损耗是普通、R2.5、R3 分别有 246、218、256 个组内奖励全同的题组入训，合计 **720/2832（25.4%）**，GRPO 优势为零。三组第 2–59 步分别有 58、50、46 步达到 [每步最多过滤 16 题的上限](../../verl/trainer/ppo/v1/replay_buffer.py#L438)，后续同分组会放行。普通组取样仅等 0.5 秒，适合先单测 `FILTER_GROUPS_MAX_FILTERED_PROMPTS_PER_STEP=24`，观察每小时非零优势组、取样等待、样本滞后及题目分布。R3 已等 130 秒，不宜直接全组放宽。

## Code 判题失败与生成吞吐

[12 月 11 日普通](../../output/1211_153401_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psx9vdnxrw45n801/log_rank0.log#L11160)、[R3](../../output/1211_153738_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psx9vd3xrw45n801/log_rank0.log#L12006)和 [12 月 12 日普通](../../output/1212_001746_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabvoxrw45n801/log_rank0.log#L11733)、[R3](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/log_rank0.log#L13341)可见 evaluator failed 分别为 2、10、1、6 条，全部是 index 8568、case_id 8ec16e311dca05b8、test_index 34。12 月 12 日[普通组](../../output/1212_001746_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabvoxrw45n801/log_rank0.log#L12107)和 [R3](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/log_rank0.log#L14308)各驱逐一题。Ray 日志会去重。两组入训回答的判题排队 p99 约 0.01 秒，无法据此推断失败请求的全量耗时。

[训练集](../../data/codecontests_ranked_psx27o1xrw45n801/README.md)第 2447 行为 1516_C. Baby Ehab Partitions Again。用排序 JSON 的 SHA-256 前 16 位核对测试集一致。[从 0 编号](../../examples/codecontests/local_runner.py#L122)的第 34 号测试输入为 98 个 2000 和 2 个 1000。checker 在读选手答案之前，先判断能否等和分割，再逐项删除重算，直到第 99 项才成功。原始循环共 1,921,301,901 次状态更新。[单次 checker 最多 5 秒](../../examples/bytedance_codecontests/checker.py#L198)。

本地 g++ -O2、C++17 仅复现这段最小删除数计算。原 `vector<bool>` 三次用时 4.966、4.850、4.852 秒，改用 `std::bitset<200001>` 和 `dp |= dp << num` 后为 0.042、0.042、0.042 秒，均先找到第 99 项。未运行模型生成代码，未复现远端负载。建议先隔离此题，或对 235 个测试验证优化版本的判定一致性后再换回。该问题影响可靠性，解释不了每步几百秒等待。

**Code 提速先试小幅增加预投。** 普通/R3 第 2–39 步分别有 44.0%/46.5% 回答达到 40,960 token，约占回复 token 的 54.1%/55.9%。前 39 步仅 946/19,968 条调用工具。12 月 12 日 01:15–02:05 无验证窗口内，[普通](../../output/1212_001746_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabvoxrw45n801/rollout.log)和 [R3](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/rollout.log)单引擎快照的运行请求中位数为 54、63，KV 使用率中位数 26.3%、30.2%，排队 p90 均为 0。先在 R3 单测预投从 2 批调到 3 批，保持每题采样数、长度、过滤和预计算不变，比较完整有效组/小时、KV 抢占、滞后和整步耗时。入口硬编码了 2，直接从外部 export 会被覆盖。12 月 10 日大批量长序列的 KV 饱和结论不宜直接套用。

**Math 提速优先减少旧权重切换。** 仅 Math R3 预计算 old，其余作业会 [保存及恢复 CPU 权重](../../verl/trainer/ppo/v1/trainer_separate_async.py#L209)。普通组可单测 `PRECOMPUTE_OLD_LOG_PROBS=true`，比较取样加 old 与整步时间。[预计算会先取齐两个本地批次](../../verl/trainer/ppo/v1/trainer_base.py#L677)，可能增加取样等待。五组还每步记录 MLP 隐状态并以 1/8 轨迹做 log prob 分解，非诊断作业可分开试降频到每 10 步。没有同机消融，不能承诺具体加速比。

## 追加复核 R3 的 parameter 与验证表现

12 月 12 日对齐同一版本的判分规则，使用上述凌晨五组更长的日志窗口，并将中午更新判分后的 Code 作业单列。以每个验证点的原始 acc 计算 pass@1。Math 合并 AIME 2024–2026，每年各 30 题、每题 8 条，Code 使用 LiveCodeBench 175 题、每题 4 条。各组分别训练，未固定相同轨迹。

### R3 的差距主要出现在首次更新前

每轮 2 次局部更新。对同一窗口内的抽样 token 合并 `r3_logprob/local_step/{0,1}/cross/sum_s2` 和 `n_tokens` 后计算 RMS，单位为 nat/token。全量实际 log ratio 用 `staleness_log_diff/token` 的 count 加权合并均方后开方。最后一列为各步 `actor/pg_clipfrac` 均值。

| 作业 | parameter 全轮 | local 0 同权重 | local 1 已更新一次 | 实际 new − old | PPO 裁剪率 |
|---|---:|---:|---:|---:|---:|
| [Math 普通 1–100](../../output/1212_000802_math_grpo_muon_64bs_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl4rl32_ut0.9_g32_psxabt2xrw45n801/log_rank0.log#L21315) | 0.00705 | 0 | 0.00995 | 0.01733 | 0.01857% |
| [Math R2.5 1–100](../../output/1212_001006_math_grpo_muon_64bs_r2.5_qwen35_35b_a3b_grpo_R2.5_m0.01_lockfalsea2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1us65xru4vuomj/log_rank0.log#L19754) | 0.00699 | 0 | 0.00999 | 0.01441 | 0.00868% |
| [Math R3 1–100](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L25375) | 0.01028 | 0.01025 | 0.01032 | 0.01027 | 0.00037% |
| [Code 普通 1–39](../../output/1212_001746_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabvoxrw45n801/log_rank0.log#L17493) | 0.00796 | 0 | 0.01137 | 0.01986 | 0.03527% |
| [Code R3 1–39](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/log_rank0.log#L21067) | 0.01169 | 0.01154 | 0.01185 | 0.01159 | 0.00046% |

[指标实现](../../verl/trainer/ppo/logprob_decomposition.py#L346)将 parameter 定义为固定 rollout 路由的两次打分之差 S=b−c。R3 用真正的训练前向与 old 推理前向，普通和 R2.5 用[两次诊断 replay 推理](../../verl/workers/engine_workers.py#L466)。[V1 在 old 后为 R3 重排样本](../../verl/trainer/ppo/v1/trainer_base.py#L2273)，普通和 R2.5 沿用原分配。[Math R3](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L2678) 的 200 次和 [Code R3](../../output/1212_001541_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psxabuyxrw45n801/log_rank0.log#L3820) 的 78 次局部批次中，每次都至少有一个 DP 分片记录的抽样行数或 token 数改变。以前的[固定权重与路由对照](../../output/diagnostics/math_fixed_routes_20261208/order.json)支持分批和顺序影响测量，尚未在这批作业中单独隔离分批、内核和训练/推理路径的影响。

Math 全轮 S 均方乘 10⁶ 后，R3 为 53.47 + 52.29，普通组为 0 + 49.68。各项用对应 local 的 sum_s2 除以本组全轮总 token 数。**两组均方差中的 95.3% 来自 local 0**。这是统计分解，不能将 95.3% 解释为某一种内核的因果贡献。两次局部更新使用不同样本，不能把两列 RMS 相减当作纯权重变化。[第 94 步](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L23824)出现全窗口最大 S，local 0/1 为 0.01404/0.01064，峰值在首次更新之前，[重排日志](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L23675)也显示分片变化。

若看成分占比，全层 R3 训练与 replay 复用同一输出，routing 按定义为零。令 H 为 old replay 减 rollout，D 为训练减 rollout。Math R3 的 ΣS²/ΣD² 为 27.87%，2ΣSH/ΣD² 为 −28.53%，两项大体抵消。总差 RMS 0.01948，H 为 0.01954。约 99.3% 全量有效 token 被归入旧版本或跨版本组，H 含异步版本差。交叉项受共用的 old 打分影响，不能由负值推断优化器自动纠偏。

### 成绩与不确定性

按相同题面配对，先对每题跨指定验证点、所有回答求平均，再对题目等权。用 NumPy default_rng(124) 对题目差值有放回重采样 20,000 次，报告 2.5% 和 97.5% 分位数。区间只描述题目层面的不确定性，不含更换训练种子的波动。

| 比较窗口 | R3 pass@1 | 对照 | R3 减对照，百分点 | 95% 配对区间 |
|---|---:|---:|---:|---:|
| Math 第 10–100 步每 10 步，普通 | 86.72% | 86.53% | +0.19 | [−0.49, +0.92] |
| 同窗口，R2.5 | 86.72% | 86.33% | +0.39 | [−0.36, +1.18] |
| Math 仅第 100 步，普通 | 86.39% | 87.22% | −0.83 | [−3.33, +1.67] |
| 凌晨 Code 第 10、20、30 步，普通 | 66.00% | 64.81% | +1.19 | [−0.67, +3.14] |
| 中午 Code 仅第 10 步，[R3](../../output/1212_122017_code_grpo_muon_R3_multiturn_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl8rl40_ut0.9_g32_psx1v6amxru4vuomj/log_rank0.log#L7864) 与 [普通](../../output/1212_121748_code_grpo_muon_multiturn_qwen35_35b_a3b_grpoa2r2_cp4ep8_pl8rl40_ut0.9_g32_psxap7cxrw45n801/log_rank0.log#L7143) | 63.14% | 61.29% | +1.86 | [−2.00, +5.71] |

12 月 10 日 20K Math 第 50、60、70、80 步平均确有 [R3](../../output/1210_104413_math_grpo_muon_64bs_qwen35_35b_a3b_grpo_R3a2r2_cp2ep8_pl4rl20_ut0.9_g32_psx1t10yxru4vuomj/log_rank0.log#L31140) 80.49% 低于[普通](../../output/1210_104340_math_grpo_muon_64bs_qwen35_35b_a3b_grpoa2r2_cp2ep8_pl4rl20_ut0.9_g32_psx1tu74xru396rfe/log_rank0.log#L20263) 81.42% 和 [R2.5](../../output/1210_105004_math_grpo_muon_64bs_r2.5_qwen35_35b_a3b_grpo_R2.5_m0.01_lockfalsea2r2_cp2ep8_pl4rl20_ut0.9_g32_psx8jqaxrw45n801/log_rank0.log#L22138) 81.63% 的现象，旧作业没有同样的 local 分解。12 月 12 日 Math R3 每 10 步 S RMS 在 0.01010–0.01051 之间，与下一验证区间 pass@1 变化的 Pearson r 约 −0.34，仅 9 对，不能确认稳定预测关系。高 S 也同时出现在[第 80 步 88.33%](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L20970)和[第 100 步 86.39%](../../output/1212_002955_math_grpo_muon_64bs_warmup8_qwen35_35b_a3b_grpo_R3a2r2_cp4ep8_pl4rl32_ut0.9_g32_psx1vn3rxru396rfe/log_rank0.log#L25375)附近。

建议在固定 DP、微批成员、顺序和 rollout 路由下，分别用周期起点及更新一次后的权重，均走同一 replay 推理路径。另测同权重下的训练与推理差异。若前者仍大，再固定其他条件做学习率与多种子对照，避免直接因当前 S 较大就降低学习率。
