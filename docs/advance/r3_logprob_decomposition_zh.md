# V1 异步训练中的 R3 log prob 分解

每次 optimizer 更新都用该次训练前向的生成 token log prob 作为 $a$，用严格回放 rollout 路由的当期 log prob 作为 $b$。在全层 R3 中，$a$ 和 $b$ 直接复用同一份训练输出。抽样 native 前向仍用于单独记录 `native_minus_replay`。下文以 `separate_async` 为例。

V1 在全层 R3 的比例抽样后均衡分配诊断前向。DP 与机器间负载均衡、补行开销和逐微批次计时见 [R3 抽样负载均衡与 Actor 耗时排查](r3_sample_balance_zh.md)。

## 实验配置

在使用共享模板的 R3 实验脚本里设置下面两个环境变量。分解默认关闭；开启后的默认抽样比例为 1/8。

```bash
export LOGPROB_DECOMPOSITION_INTERVAL=1
export LOGPROB_DECOMPOSITION_SAMPLE_FRACTION=0.125
```

`INTERVAL=1` 表示每个 trainer 全局步都观测，`N` 表示每 N 个全局步观测一次。采样比例取值为 $(0,1]$。实验需要启用 rollout 路由记录和 `rollout.calculate_log_probs`，非 V1 训练和 R2.5 还需设置 `algorithm.rollout_correction.bypass_mode=false`。[模板配置](../../scripts/hope/qwen3_30a3b_template.sh)

## 四个值和权重时点

### 原算法使用 R2.5 时如何比较

[R2.5](r25_router_replay_zh.md) 的两种锁定设置均取实际训练路由的分数作为 $a$。额外对照始终使用严格 rollout 路由。因而 `routing`、`policy_update_log_ratio` 和 `token_flip/` 的训练侧都包含 margin 的影响。锁定时 new 沿用 old 选中的 ID。关闭诊断可保留每次 old 评分和 new 更新各一次前向的预算。

### 原算法使用 native 路由时如何比较

V1 Megatron 的 TIS、IcePop 和纯 score centering 实验可保持
`ROUTING_REPLAY_MODE=disabled`、原 loss 和 `BYPASS_MODE=false`，设置
`LOGPROB_DECOMPOSITION_INTERVAL=1` 即可记录下表中的同一组差值。共享模板会为此开启 rollout 路由采集。
直接使用 Hydra 配置时还需要显式打开 `rollout.enable_rollout_routing_replay` 和 `rollout.calculate_log_probs`。

在这个模式下，$a$ 取自正常 native 训练前向。$b$ 在每次被观测的 optimizer 更新前对该批完整轨迹做一次只读 replay；
$c$ 在计算正常 old log prob 时，用当时驻留的周期起点权重额外做一次全批 replay，单独存入
`r3_old_replay_log_probs`。训练仍使用原 native `old_log_probs`、原样本顺序和原 loss 输入。
抽样比例决定哪些轨迹报告 $R,S,D$ 和交叉项；因为要保留全量 $b-d$ 和分组 $c-d$，调低比例不会减少这两次 replay。
可以调大 interval 来降低开销。

### V1 全层 R3 下的 bypass 诊断

`BYPASS_MODE=true`、`ROUTING_REPLAY_MODE=R3`、`LOGPROB_DECOMPOSITION_INTERVAL=1` 可以同时开启。
PPO 仍用 rollout 分数 $d$ 作分母，实际对数比为 $a-d$。观测步在同步周期起点仅做一次全批严格回放，
将 response 分数 $c$ 单独写入 `r3_old_replay_log_probs`。训练前向复用 $a=b$，诊断时 $f=c$，
所以 `routing` 和 `routing_old` 为零，`policy_update_log_ratio` 等于 `parameter`。
当前权重的原生路由差异看抽样的 `native_minus_replay`。降低抽样比例只能减少当期 native 前向的工作量。
separate_async 后续本地步仍需临时恢复周期起点权重，调大观测间隔可减少快照和回放开销。

### V1 原生路由下的 bypass 诊断

[数学脚本](../../scripts/hope/qwen35/math/math_grpo_a2r2_muon_64bs_bypass.sh) 使用
`BYPASS_MODE=true`、`ROUTING_REPLAY_MODE=disabled` 和 `LOGPROB_DECOMPOSITION_INTERVAL=1`。
PPO 始终使用 rollout 分数 $d$ 作为分母，实际训练对数比是 $a-d$，对应抽样的 `total`。
为与普通 GRPO 对照，下文的 $f$ 在 bypass 下取周期起点的 native 诊断分数。
`policy_update_log_ratio` 仍然衡量 $a-f$，`routing_old` 衡量 $f-c$。不计算 TIS 的 `token_flip/`。

观测步在周期起点权重上做全批 native 和严格 replay 两次只读前向。Actor 仅将 response 分数
`r3_old_native_log_probs`、`r3_old_replay_log_probs` 写入 TransferQueue。
每次 optimizer 更新前另做全批 replay 得到 $b$。separate_async 保持边采样边更新，后续本地步
通过 CPU 快照临时恢复周期起点权重，诊断完恢复当前权重。采样比例只控制统计范围。
调大 interval 可减少前向和权重搬运开销，设为 0 可完全关闭这组诊断。

### 三种训练路由的策略更新比值

对同一上下文和生成 token，定义
$e=\pi_{\rm new}(y\mid x,z_{\rm new})/\pi_{\rm old}(y\mid x,z_{\rm old})$。
分子取自本次 optimizer 更新前的正常训练前向，分母取自周期起点训练实际使用的 old 前向打分
`old_log_probs`。这项指标复用已有分数，不会增加前向次数，也不参与 loss。
它衡量当前 Actor 相对 old Actor 的变化。rollout 生成版本相对周期起点的差异仍看
`async_stale_system_diff`。全层 R3 中，两端均走严格回放，抽样的 $\log e$ 与 $b-c$ 使用相同的分数。R2.5 和原生训练使用各自的实际 old 分数；额外的 old replay 分数仅用于 $c$。

令 $f$ 为训练实际使用的 old log prob，$c$ 为同一权重下严格回放 rollout 路由的 old log prob。
对同一抽样 token，`routing_old` 取 $f-c$，即实际 old 概率除以 old 回放概率的对数。
全层 R3 下 $c=f$，该项为零。原生和 R2.5 复用 `r3_old_replay_log_probs` 和 `old_log_probs`，无需额外前向。
逐 token 有 $a-f=(a-b)+(b-c)-(f-c)$，即
`policy_update_log_ratio = routing + parameter - routing_old`。不能将各项 RMS 直接相加减。

**直接比较 `r3_logprob/policy_update_log_ratio/token/rms` 和 `r3_logprob/parameter/token/rms`。**
两者使用同一批抽样轨迹、同一有效 token 掩码、同一更新时点和同一套统计。
前者取 $\log e$，沿用训练配置为 new 和 old 选定的路由。后者取 $b-c$，两次都固定 rollout 路由。
两策略打分一致时，对数差 RMS 为 0。sequence 先在行内对有效 token 的有符号差值求和，再跨行统计。
若要看全量对数差，使用 `r3_logprob/staleness_log_diff`。

**历史曲线迁移**。旧版 V1 全层 R3 的 `routing` 可与新指标 `native_minus_replay` 对照。旧版 `total` 和涉及 routing、total 的交叉项使用 native 分数，不能与新值直接拼接。旧 DataProto 指标还使用了更新后的权重。本次将全量概率比 `staleness_ratio` 改名为 `policy_update_ratio`，将抽样对数差 `staleness_diff` 改名为 `policy_update_log_ratio`。
更早版本如用 `staleness_diff` 记录全量概率比，应对照 `policy_update_ratio`。旧的 `staleness_log_diff_sampled` 对应 `policy_update_log_ratio`。
不要跨版本直接拼接同名曲线。仅凭旧均值无法还原对数差 RMS。

以下表格列出 `r3_logprob/policy_update_ratio` 下的全量概率比统计。

| 字段后缀 | 统计口径 |
| --- | --- |
| `token/mean` | $e$ 的算术均值。覆盖每次被观测更新中所有真实行的有效 response token，不按 IS 权重或 R3 抽样过滤 |
| `sequence/mean` | 每行先对有效 token 的 $e$ 求积，再对非空行取算术均值 |
| `{token,sequence}/rms` | 原始比值的均方根 $\sqrt{\mathbb E[e^2]}$。两策略完全一致时为 1 |
| `{token,sequence}/log_rms_ratio` | 上述均方根的自然对数。长序列乘积溢出时仍可读 |
| `{token,sequence}/mean_log_ratio` | 对数比的算术均值。策略一致时为 0，原始比值为 1 |
| `{token,sequence}/log_mean_ratio` | 比值算术均值的对数。在长序列乘积超出 FP64 范围时仍可读 |
| `{token,sequence}/{count,invalid_count}` | 参与统计的有限对数比个数和排除的非有限个数。行内有非有限有效 token 时，该行不参与 sequence 均值 |

这些曲线按有效 response token 统计，不按 loss 的重要性权重加权。IcePop 权重为零且 response mask 有效的 token
仍参与对应统计。纯 score centering 取生成 token 的原始 log prob，correction 仅进入训练目标。
比较三个算法时分别运行实验。额外前向和路由传输会影响吞吐，异步任务的样本到达顺序和版本分布也可能变化。

### TIS 和 IcePop 的 `token_flip/` 指标

上面的 native 诊断模式在 vanilla PPO、token 级 TIS 或 IcePop、无 IS 批归一化和无额外拒绝采样时自动记录。沿用分解的观测间隔，覆盖整批真实行的有效 response token。无需额外模型前向。纯 score centering、全层 R3 和含额外路由权重的训练不报这组指标。

固定生成前缀、advantage 和 old/new 权重，只比较 **native → replay**。native 使用训练的实际 IS 权重，replay 用 $c-d$ 和相同的 TIS 或 IcePop 阈值重算权重。两边分别使用自己的 new/old 比值计算 PPO 截断。令 $C$ 为加权 PPO 单 token 损失对 new log prob 的导数，计入非对称截断和 dual clip，取 batch reduction 之前的值。on 表示 $C$ 非零，off 表示为零。它只反映 PPO 这一项的标量系数，无法表示专家参数的完整梯度。

| `token_flip/` 后缀 | 含义 |
| --- | --- |
| `n_tokens`、`zero_adv_tokens`、`invalid_tokens` | 参与比较的有限且非零优势 token 数、另计的零优势数、排除的非有限数 |
| `on_to_off_count`、`on_to_off_rate` | 假设切到 replay，PPO 系数从非零变为零的数量及其占 `n_tokens` 的比例 |
| `off_to_on_count`、`off_to_on_rate` | 同口径下从零恢复为非零的数量和比例。原生 IcePop 权重为零的 token 仍可参与比较 |
| `i_mean`、`i_rms` | $I=\log e-(b-c)$ 的均值和均方根，单位为 nat。即 native 减 replay 的 log PPO 比值差 |
| `coeff_relative_l1` | $\sum |C_{replay}-C_{native}| / \sum |C_{native}|$。即使没有翻转也可能非零，可以大于 1 |

DP、optimizer 更新和 V1 本地步合并时，先累加计数及 `sum_i`、`sum_i2`、`native_coeff_l1`、`coeff_delta_l1`，再计算比例和均方根。分母为零时不报对应派生指标。重复训练同一 token 时按每次被观测的更新分别计数。

### 原算法使用全层 R3 时的数据来源

四个值都对应**同一上下文中实际生成的那个 token**。令 $z_q$ 表示 rollout 记录的专家路由，$\theta_0$ 表示当前同步周期起点的 Actor 权重。

| 量 | 权重和路由 | 数据来源 |
| --- | --- | --- |
| $a$ | 本次更新前的 $\theta$，走 $z_q$ | 正常训练前向，与 $b$ 同源 |
| $b$ | 同一次更新前的 $\theta$，走 $z_q$ | 正常 R3 训练前向的 log prob，全量复用 |
| $c$ | 周期起点的 $\theta_0$，走 $z_q$ | PPO 已计算的 `old_log_probs` |
| $d$ | rollout 生成该 token 时的实际权重和路由 | 采样器已记录的 `rollout_log_probs` |

以 `parameter_sync_step=4`、每个本地批次更新一次为例，四批的 $(a,b)$ 分别用 $\theta_0,\theta_1,\theta_2,\theta_3$，四批的 $c$ 都用 $\theta_0$。若另开实验开关 `PRECOMPUTE_OLD_LOG_PROBS=true`，Actor 会在第一次更新前逐批算完四批的 $c$，省去后续为计算 old log prob 而保存、切换和恢复权重的开销。这个开关独立于轨迹抽样，默认关闭。[V1 训练循环](../../verl/trainer/ppo/v1/trainer_base.py) · [异步 old 权重管理](../../verl/trainer/ppo/v1/trainer_separate_async.py)

## 1/8 抽样实际算多少

假设 `train_batch_size=36`、`rollout.n=16`、`parameter_sync_step=4`，每个 prompt 都有 16 条完成的轨迹。一个周期共 576 条，分四批，每批 9 个 prompt、144 条轨迹。每个 prompt 随机选 2 条，每批共选 18 条，整个周期共选 **72 条**。

抽样发生在额外前向之前。抽样单位是 `(prompt uid, session_id)`，一个 session 有多行输出时会一起入选。全层 R3 每次更新先用入选行计算独立的 native 对照，再用整批训练前向得到 $a=b$。并行调度有时需要补行，这些行不计入抽样统计。1/8 描述的是轨迹比例，实际计算量还取决于选中轨迹的 token 长度。[采样与指标实现](../../verl/trainer/ppo/logprob_decomposition.py) · [Worker 前向顺序](../../verl/workers/engine_workers.py)

## 日志指标和版本分组

下表的指标都在 `r3_logprob/` 下。token 统计使用有效 response token；sequence 统计先对每行有效 token 的**有符号差值求和**，再对这些行计算统计量。

| 指标 | 逐 token 差值 | 观测范围 |
| --- | --- | --- |
| `replay_residual` | $b-d$ | 每次训练前向的全量有效 token |
| `system` | $H=c-d$ | 全量中的 fresh 组 |
| `async_stale_system_diff` | $H=c-d$ | 全量中的 stale 或跨版本组 |
| `routing` | $R=a-b$ | 抽中轨迹，同权重下改变路由的差 |
| `parameter` | $S=b-c$ | 抽中轨迹，固定 rollout 路由后当前权重与周期起点的差 |
| `routing_old` | $f-c$ | 抽中轨迹，同一 old 权重下实际训练打分减严格回放打分 |
| `native_minus_replay` | 自主选专家的 log prob 减 $b$ | 全层 R3 的独立抽样对照 |
| `policy_update_log_ratio` | $\log e$ | 全部受支持的训练路由。与 parameter 同一抽样，使用训练实际采用的 new 和 old 路由 |
| `total` | $D=a-d$ | 抽中轨迹，实际训练前向与 rollout 生成分数的总差 |

V1 async 以 $v=\text{global\_steps}-1$ 为周期起点版本。若生成版本上下界均为 $v$，该行的 $c-d$ 进入 `system`，衡量同版权重下的后端差异。若 $0\leq v_{\min}<v$ 且 $v_{\min}\leq v_{\max}\leq v$，则进入 `async_stale_system_diff`，其中同时包含版本差与后端差。例如 $v=10$ 时，版本范围 $[10,10]$ 属于 fresh，$[9,9]$ 和 $[9,10]$ 都属于 stale；跨版本续写的整行有效 token 一起归组。缺失、无效或超前的版本标签会跳过这两个分组。多个 PPO epoch 复用同一批时，固定的 $c-d$ 每行只计一次，$b-d$ 则随每次实际训练前向记录。

## 三个交叉乘积和怎么读

在四个值齐全的同一个 token 上，$D=R+S+H$，且 $b-d=S+H$。观察三个分量的 RMS 只能看到各自的幅度。要判断它们在同一批 token 上相互放大还是抵消，可以用 `r3_logprob/cross/` 下的原始和。

| 日志字段 | 原始量 |
| --- | --- |
| `sum_rs`、`sum_rh`、`sum_sh` | $\sum RS$、$\sum RH$、$\sum SH$ |
| `sum_r2`、`sum_s2`、`sum_h2`、`sum_total2` | $\sum R^2$、$\sum S^2$、$\sum H^2$、$\sum D^2$ |
| `n_tokens`、`invalid_tokens` | 参与求和的有限 token 数，以及抽中有效位置中因非有限值排除的 token 数 |

各项在同一组抽中且有限的 token 上以 FP64 累加。令 $N$ 为这里的 `n_tokens`，且 $N>0$，则 $R$ 与 $S$ 对总均方的交叉贡献为 $2\,\text{sum\_rs}/N$。正值表示两项总体相互放大，负值表示总体抵消。例如某个 token 上 $R=2,S=-1,H=0$，三个分量的平方和是 5，交叉贡献 $2RS=-4$，所以总差的平方为 1。

合并多个 step 时，先分别加总各字段和 $N$，再算均值或 RMS。可用下面的恒等式核对同一采样集合内的结果，允许浮点舍入误差：

```text
sum_total2 ≈ sum_r2 + sum_s2 + sum_h2 + 2 × (sum_rs + sum_rh + sum_sh)
```

版本标签只决定全量 $c-d$ 的分组。抽中轨迹即使缺少有效版本标签，只要四项差值有限，仍计入交叉统计。因此 `sum_h2` 也包含 stale 轨迹上的锚点与 rollout 差异。读图时，全量 `system/token/rms` 的分母仅覆盖 fresh 组，交叉项的分母应使用 `cross/n_tokens`。[英文说明](r3_logprob_decomposition.md)

当 V1 的 `parameter_sync_step > 1` 时，每个全局步除上述汇总指标外，还会在 `r3_logprob/local_step/{k}/`（`k = 0, 1, ..., parameter_sync_step - 1`）下零额外前向地分步记录该本地批次的 `cross/*`、核心分量的 `token/rms`（`routing`、`routing_old`、`native_minus_replay`、`parameter`、`policy_update_log_ratio`、`total`、`replay_residual`、`system`、`async_stale_system_diff`），以及 `system` 和 `async_stale_system_diff` 的 `token/count`。其中 `local_step/0` 对应首次更新前的同权重基线（$\theta = \theta_0$），可直接用于区分同权重数值差与后续 `local_step/1..k` 的更新变化。

## Actor 通信与统计开销

V1 开启分解后自动使用以下路径。每次被观测的 optimizer 更新在全层 R3 下为 `native_minus_replay` 保留一次抽样 native 前向。即使 `ppo_micro_batch_size_per_gpu=1`，统计函数处理的仍是本次更新在本 rank 上合并后的多行输出。

| 阶段 | Actor 的处理 | 影响 |
| --- | --- | --- |
| native 前向前 | `_infer_sampled_native` 在选行前裁掉训练专用字段。仅在启用 `routing_reweight` 时保留 `routed_experts` | 通常可以省去大路由表的重新组装和上卡拷贝。正常 R3 训练仍使用原批次的 rollout 路由 |
| native 前向后 | 诊断调用只返回本地 response 分数，跳过通用推理的指标后处理 | 有 DP 组时，每次调用省去占位 loss 的一次 `all_reduce` 和指标字典的一次 `all_gather_object` |
| 取回训练和诊断分数 | `response_log_probs_cpu` 按每行长度截取预测 response 的位置，向前错一位对齐目标 token，再合并拷到 CPU | 省去 prompt 分数的设备到主机传输 |
| 统计和上报 | `preupdate_logprob_metrics` 按行取有效 token，仅在抽中行计算 $R,S,D$、交叉项和闭合误差。训练指标随原有 DP 字典一起聚合 | 避免把整批张量补到最长回答。后续 PPO epoch 跳过全量 $H$ 分组，仍计算抽样交叉项所需的 $H$ |

DP 调度仍有一次抽样行数的 `MAX all_reduce`（DP 大于 1）。各 rank 按最大行数和流水线调度要求补齐。即使某个 rank 一条都没抽中，只要其他 rank 有样本，它也要参与前向。补行消耗算力，统计时会丢弃。排查 Actor 时延时，可以分别计时 native 前向、正常训练和 CPU 统计，同时比较各 rank 的真实抽样 token 数与补行 token 数。仅凭 `cross/n_tokens` 无法还原实际前向工作量。[Worker 调度与推理](../../verl/workers/engine_workers.py) · [逐行统计与聚合](../../verl/trainer/ppo/logprob_decomposition.py)

### 本地 CPU 对照

下表只计 `preupdate_logprob_metrics` 的耗时。单线程 CPU，每组 48 条合成轨迹，每隔 8 条取 1 条，共抽 6 条。新旧实现交替运行各 12 次，去掉各自前 2 次后取中位数。

| 每组 response 长度 | 原全量 padding | 按有效 token 统计 |
| --- | ---: | ---: |
| 4 条 16K，44 条 1K | 36.8 ms | 6.6 ms |
| 48 条均为 1K | 7.3 ms | 4.8 ms |

混合长度组有 110,592 个有效 token，原实现每个全量矩阵需要 786,432 个位置。两组新旧输出的 130 个指标都在浮点容差内一致。逐行求和顺序改变可能带来舍入差异。上述计时仅覆盖 CPU 统计，多机 GPU 训练的整步收益仍需实测。

### 回归检查

在仓库根目录运行以下 CPU 回归。分解用例对照稠密实现，覆盖行内掩码、空回答、非有限值、DP 补行、多轮 PPO 和版本分组。TransferQueue 可能把每行两个版本号组成 jagged NestedTensor，读取时先按行 `unbind()`，再逐行 `tolist()`。[V1 分解测试](../../tests/trainer/ppo/v1/test_logprob_decomposition_on_cpu.py)

```bash
.venv/bin/python -m pytest -q \
  tests/trainer/ppo/v1/test_logprob_decomposition_on_cpu.py \
  tests/trainer/ppo/v1/test_v1_router_metrics_on_cpu.py \
  tests/trainer/ppo/test_routing_reweight_on_cpu.py
```

另用本机双进程 Gloo 和模拟模型输出检查过单侧零抽样。两个 rank 均完成前向，补行对抽样计数的贡献为零，普通推理仍返回完整分数和指标。
