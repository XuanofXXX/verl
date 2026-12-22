# Dive into R3：按优势选择路由会留下什么梯度？

2026-12-13。下文是条件推导和 CPU 合成验证。尚未用真实 MoE 反传检验效应大小、方向或验证收益。所有梯度按最大化目标书写，代码最小化负目标。

## 1. 先区分三个目标

设 $h_t=(x,y_{<t})$，$q$ 是**实际采样**条件分布，$p_N$ 是训练端当前权重的自主路由分布，$p_R$ 是同一权重按 rollout 记录的专家 ID 打分的分布。$p_N$ 也不一定等于部署引擎的分布。固定前缀时，路由用预测当前 token 的位置以及此前的路径，不能用采到当前 token 后才产生的路由。假定给定前缀和必要的生成状态后，预测位置的路由先于当前动作确定。对 hard top-k 在选中集合局部不变处求导，[R3 仍由训练端计算 gate 权重](../../verl/utils/megatron/router_replay_patch.py#L922)。不存在一个必须再乘上的随机专家动作概率。

对不显含参数的序列奖励，原生策略的目标和梯度为

$$
J_N=\sum_\tau P_N(\tau)R(\tau),\qquad P_N(\tau)=\prod_t p_N(y_t|h_t),
\quad \nabla J_N=\mathbb E_{P_N}\sum_t (R-b(h_t))s_{N,t},\quad s_{j,t}=\nabla\log p_j(y_t|h_t).
$$

这来自对乘积求导和 $\sum_y p_j(y|h)s_j(y,h)=0$。若 $P_N$ 的支持集被生成分布 $Q$ 覆盖，整序列乘 $P_N/Q$ 可精确换测度。截断采样可能破坏支持条件。只换当前动作的分布会保留旧前缀分布和未来续写带来的回报，不能还原整个 $\nabla J_N$。

[PPO](https://arxiv.org/abs/1707.06347) 冻结 old 的前缀分布和优势。未剪切时 $\mathbb E_{p_{0,j}}[r_j A]$ 对当前参数的导数是 $\mathbb E_{p_{0,j}}[r_j A s_j]$，其中 $r_j=p_j/p_{0,j}$。切换到 rollout 数据后，可选用 $w_j=p_{0,j}/q$，也可截断或省略。对固定路径、完整支持、未截断且未裁剪的情形，$w_jr_j=p_j/q$，因此 $\mathbb E_q[w_jr_js_j|h]=0$。这只消掉该路径当前动作的均值项。R3 在冻结的旧专家路径上优化 surrogate，自主策略的 Jacobian 仍可能不同。

[GRPO](https://arxiv.org/abs/2402.03300) 在这里用同题完整会话的 $A_i=(R_i-\bar R)/(\hat\sigma+\epsilon)$ 或仅减均值。组内和为零不推出每个前缀的条件均值为零。即使 on-policy，独立同分布的 $n$ 条轨迹只减含自身的均值、按轨迹求和再平均时，期望梯度也多出 $(n-1)/n$ 因子，除随机标准差后一般不能只靠这个常数还原。V1 [取每个 session 最后一行算优势，再广播](../../verl/trainer/ppo/v1/utils.py#L150)。只在完整且中心化的组使用下文公式。

## 2. PPO 的符号不对称和 score 均值

对齐 [vanilla loss](../../verl/trainer/ppo/core_algos.py#L1325) 和 [worker](../../verl/workers/utils/losses.py#L219)，排除 entropy、KL、RSPO、额外正则和数值保护边界。设 $l<1<u<c$，PPO 先取 $\min(r A,\operatorname{clip}(r,l,u)A)$，负优势时再和 $cA$ 取较大者。$w$ 为冻结的外部权重，未开时取 1。忽略折点，令

$$
F_j^+=w_jr_j{\bf1}[r_j<u]s_j,\qquad
F_j^-=w_jr_j{\bf1}[l<r_j<c]s_j .
$$

写 $A^+=\max(A,0), A^-=\max(-A,0)$。正样本用 $j$、负样本用 $k$ 的 token 梯度为 $A^+ F_j^+-A^- F_k^-$。这包含 NN、RR 和两个交叉方向。两个分支各用匹配的 old/new 定义。按结果选路由会依赖未来，不能把选出的比值当成单一因果策略的精确 IS。

对固定前缀，令 $M=(F_j^++F_k^-)/2,\ D=(F_j^+-F_k^-)/2$。直接展开得到

$$
\mathbb E[g|h]=
\operatorname{Cov}(A,M|h)+\mathbb E[A|h]\mathbb E[M|h]
+\operatorname{Cov}(|A|,D|h)+\mathbb E[|A||h]\mathbb E[D|h].
$$

[Score Centering §3–4](https://arxiv.org/html/2609.20807v1) 的基本情形是 $M=s,D=0$。其均值项与 $\mathbb E_q[s|h]=J_{\rm logits}^\top(q-p)$ 有关。纯 SC 在本库直接用校正的 logprob 乘优势，未走 vanilla PPO clipping。另见 [Baselines and Score Centering](https://arxiv.org/abs/2610.22263)。当 $j=k$ 但 clip 生效，$D$ 也可能非零。均值项是相对于给定协方差目标的分解，不能等同于相对真实回报梯度的全部偏差。

例如 $A$ 独立等概率取 $\pm1$，$q(1)=p_R(1)=0.5$ 表示二分类采样成功概率与回放分支均为 0.5，$p_N(1)=0.6$。两分支的 logit 对共享标量参数导数均为 1。各自 new=old 且 $w=1$，有 $s_R=y-0.5,s_N=y-0.6$。即使没有奖励信息，RN 仍有期望梯度 $+0.05$，NR 为 $-0.05$。在 $q=p_R$ 的这个点，冻结 $q$ 时 RN 的均值项沿 $+\nabla D_{\rm KL}(q\|p_N)$，NR 相反。若用精确动作 IS 且不裁剪，两者在这个例子中都为零。不能据此断言某方向总是有害。

## 3. 不需要完整词表的检验

固定同题 $n$ 条会话、参数、两条可能路径的 old/new、mask、外部权重和 token-mean 分母 $Z$。令 $B_{j,i}^{\pm}=\sum_{t\in i} F_{j,it}^{\pm}$，只含有效预测位置。把同题优势在会话之间均匀随机排列，正负分支随新符号重选。由于每个位置收到正负绝对优势的期望均为 $m=n^{-1}\sum_i A_i^+=n^{-1}\sum_i A_i^-$，

$$
G_{jk}=\frac1Z\sum_i(A_i^+B_{j,i}^+-A_i^-B_{k,i}^-),\qquad
U_{jk}=\mathbb E_{\rm perm} G_{jk}=\frac{m}{Z}\sum_i(B_{j,i}^+-B_{k,i}^-).
$$

$U$ 度量切断优势与会话对应关系后，条件平均梯度还剩多少。它和固定前缀的总体 score 漂移是不同的统计量。若同路径且没有符号裁剪，$U_{jj}=0$，即使仍有前缀级漂移。若切换样本会改变其他行的数值路径、权重归一化或掩码，上式只描述冻结两套前向的离线反事实。分布式下先汇总完整 prompt 组，不能在单个微批次内置换。

线性关系 $U_{RN}+U_{NR}=U_{RR}+U_{NN}$ 也适用于 $G$。因此普通四格交互差恒为零。要看交换正负路由产生的变化，可用 $(U_{RN}-U_{NR})/2$，同时报告 RR、NN 的裁剪残差。先在不裁剪时做，再恢复真实设置。可用两路 teacher forcing，直接把公式中的标量系数 detach 后乘各自 logprob，合并求导。不需要枚举排列或 sampler top-k。只有五个采中 logprob 的历史聚合量无法还原这些向量。

## 4. 二值奖励下的一个简化

若组内只有两个奖励值，较高值占比 $f$，直接代入可得 $A_i^+-m=(1-f)A_i$ 和 $A_i^--m=-f A_i$。因此

$$
G_{RN}-U_{RN}=\frac1Z\sum_i A_i[(1-f)B_{R,i}^++f B_{N,i}^-].
$$

没有符号相关的裁剪时，右侧恰为 $(1-f)G_{RR}+fG_{NN}$。将整组以 $1-f$ 的概率交给 R3，否则用 Native，可在固定数据和分母时得到这个**原始梯度**的条件期望。反向 NR 的 R3 概率为 $f$。实际 PPO 裁剪、Muon 参数步长、非二值奖励下均不能直接套用等价性。$f$ 来自同组数据，仍可能重加权不同难度的问题。零方差组没有这项策略梯度。

## 5. 验证和下一步

[CPU 枚举](../../scripts/analysis/r3_advantage_gate_check.py) 可用 `.venv/bin/python scripts/analysis/r3_advantage_gate_check.py` 复现。二分类反例、精确 IS 对照、两组四会话各 24 个排列、四种路由组合、不同长度和有无裁剪均通过。用 FP64 autograd 核对解析置换均值，绝对容差 $10^{-12}$。选择比值避开折点。脚本是独立合成模型，不覆盖 V1 分布式执行。

真实试验先固定同一 checkpoint、完整同题组、DP 分片、微批次和 old/new。算 RR、NN、RN、NR 的 $G,U$，按 router、experts、共享层报告范数与夹角，用重复前向测噪声。再比较 $G$、$G-U$、$U$ 单独更新和同回放比例的随机对照，使用相同优化器状态，在独立样本上看自主路由下的变化和实际生成 reward。V1 [先算 old，再算 advantage](../../verl/trainer/ppo/v1/trainer_base.py#L742)，不能只在 new 阶段改路由。无 KL reward、无动态 mask 的试验可在 old 前用冻结奖励构建组标签，否则需保留两套分数并明确标签来源。
