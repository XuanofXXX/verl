# V1 R3 抽样负载均衡与 Actor 耗时排查

开启 R3 log prob 分解后，Actor 在每次更新前额外跑一次 native 前向，让模型自行选择专家。整批训练数据已经按长度均衡，但抽中的少量轨迹仍可能集中在某个 DP 副本。其他副本还要按最大抽样行数补齐，既浪费计算，也可能延迟下一次更新。

V1 默认按比例抽样，再在 DP 和机器之间均衡分配，无需额外开关。各项 log prob 的定义和权重时点见 [R3 分解说明](r3_logprob_decomposition_zh.md)。

## 保持 old 与 new 的样本顺序

[Qwen3.5 Math R3](../../scripts/hope/qwen35/math_grpo_a2r2_muon_64bs_R3.sh) 和 [Code R3](../../scripts/hope/qwen35/code_grpo_a2r2_muon_64bs_R3.sh) 默认设置 `R3_BALANCE_SAMPLED_ROWS=false`。[共享入口](../../scripts/hope/qwen35/run_qwen35.sh) 将它传给 `trainer.v1.r3_balance_sampled_rows`。设为 `true` 可恢复之前的诊断重排。其他 V1 作业默认仍开启重排。

关闭时，V1 保留 old 之前的全批长度均衡、原有诊断抽样和分解指标。Actor 沿用 old 的 DP 分片和行顺序，跳过下文的第二次分配和对应的 `r3_balance` 标签。抽样 native 前向仍会按 DP 最大抽样行数补齐，可能增加等待。

这两个脚本每个本地批次只做一次更新，Actor 关闭 shuffle，old 和 new 均使用动态分批，每卡 token 预算相同。保持这些条件才能对齐微批次成员和顺序。训练和推理内核仍可能产生数值差异，先看 `r3_logprob/local_step/0/parameter/token/rms` 和 `timing_s/update_actor`。

## 一个容易误判的等待案例

在启用抽样均衡前，一次 A2R1 实验记录了下面的时间。两个 rank 分别代表两台 Actor 机器。

| 阶段 | Rank 0 | Rank 8 |
| --- | ---: | ---: |
| 第一次抽样前向，3 个 micro-batch | 35.827 s | 2.369 s |
| 第一次进入 `finish_grad_sync` | 14:16:40.954 | 14:16:09.826 |
| 第一次退出 `finish_grad_sync` | 14:16:41.239 | 14:16:41.240 |
| 第二次抽样前向，4 个 micro-batch | 15.051 s | 40.063 s |

Rank 8 提前约 31 秒进入梯度同步，两边几乎同时返回。这个现象符合先到的 rank 等待其他 rank 的情况。仅凭 31 秒的调用耗时，无法判断 NCCL 实际传输了多久。第二次抽样又换成 Rank 8 较慢，因此排查时要同时看数据分配和每个阶段的时间。

这些数据说明了排查动机。均衡后的加速幅度需要另做对照实验。

## 抽样比例和诊断日志

在已满足 R3 分解前提的 V1 Megatron 实验中使用以下配置。

```bash
export LOGPROB_DECOMPOSITION_INTERVAL=1
export LOGPROB_DECOMPOSITION_SAMPLE_FRACTION=0.125
export VERL_R3_PROFILE=1
```

[A2R1 调试脚本](../../scripts/hope/math/qwen35/debug_math_grpo_a2r1_R3_16k.sh) 和 [A3R1 脚本](../../scripts/hope/math/qwen35/math_grpo_a3r1_R3.sh) 默认启用这组配置。其他实验通过[共享模板](../../scripts/hope/qwen3_30a3b_template.sh)传入，或直接设置 Hydra 参数。

| 参数 | 含义 |
| --- | --- |
| `LOGPROB_DECOMPOSITION_INTERVAL` | 每隔多少个全局 step 做一次分解。设为 0 关闭分解 |
| `LOGPROB_DECOMPOSITION_SAMPLE_FRACTION` | 每个本地批次的 session 抽样比例，默认 0.125。抽样数量向上取整 |
| `VERL_R3_PROFILE` | 设为 1 后，在带均衡标签的 PP=1 批次上记录逐 micro-batch 时间和专家负载。设为 0 可保留均衡和分配摘要，关闭详细计时 |
| `VERL_GRAD_TRACE` | 独立控制阶段日志。未设置时，`NCCL_DEBUG=INFO` 会启用它。默认不强制同步，`VERL_GRAD_TRACE_SYNC=1` 会改变等待时序 |

当 `parameter_sync_step=4` 且每批只更新一次时，下表中的 A2R1 每个观测步共抽 64 条，A3R1 共抽 72 条。多轮 PPO 会再次使用同一批入选轨迹。

## 默认抽样比例下的分配

假设每条 session 只有一行，每机 8 卡，TP=2、CP=2、PP=1，每机有两个 Dense DP 副本。下表按动态 batch、无额外流水线对齐计算。

| 布局 | 每批完整轨迹 | 1/8 抽样 | 每个 DP 的真实行数 | 每台 Actor 的真实行数 | 补齐后实际前向行数 |
| --- | ---: | ---: | --- | --- | ---: |
| A2R1 | 128 | 16 | 4、4、4、4 | 8、8 | 16 |
| A3R1 | 144 | 18 | 3、3、3、3、3、3 | 6、6、6 | 18 |

两个例子都不需要为 DP 对齐补行。若抽样行数无法整除 DP 数，各 DP 会补到相同行数。补行只参与计算，不计入分解指标。多轮 session 会整条入选，调度按行均衡，同一 session 的不同行也可能分到不同 DP。

1. **确定样本。** 按 prompt 分摊配额，在各 prompt 内随机选完整 session，排除训练 padding。随机种子随全局步和本地批次变化。
2. **均衡抽样前向。** 对长度为 $L$ 的行，沿用仓库的工作量估计 $w(L)=24576L+L^2$。用 Karmarkar–Karp 分区，兼顾每个 DP 的行数和总工作量。
3. **均衡机器。** 根据 Actor rank 到 DP 的映射和每机卡数推算节点。若每个 DP 都落在单机内，就将较重和较轻的分区搭配到各节点。跨机 DP 只做 DP 级均衡。实际放置可用 Worker 日志中的 `host` 核对。
4. **补齐整批训练数据。** 固定各 DP 的入选行，再分配剩余行，使各 DP 的训练行数相同，并继续平衡整批工作量。估算使用真实行长度，不包含后续补行和实际 MoE 路由开销。

[V1 Trainer](../../verl/trainer/ppo/v1/trainer_base.py) 在 Actor 分发前重排元数据副本。TransferQueue 按原始 key 关联路由、分数和版本，无需额外跨 DP 搬运整批张量。Trainer 保存结果时仍沿用原顺序。DP 归属和微批次组合可能改变，不能据此保证浮点结果逐位一致。

若本地批次包含多个 optimizer mini-batch，Trainer 会记录跳过重分配的警告，保留比例抽样和原有分发顺序，避免改变每次权重更新使用的样本集合。

## 从日志定位慢在哪

在本次实验的日志目录运行以下命令。

```bash
grep -F '[r3_balance]' log_rank0.log | tail -60
grep -F '[r3_profile]' log_rank0.log | grep -F 'step=1 local=0 ' | tail -100
grep -F '[grad_trace]' log_rank0.log | grep -E 'finish_grad_sync|optimizer_step' | tail -60
```

先按 `step` 和从 0 开始的 `local` 对齐同一批，再按 `host`、`dp`、`rank` 比较。Ray 汇总日志可能乱序，跨机器比较绝对时间还依赖时钟对齐。

| 标记 | 重点字段 | 判读 |
| --- | --- | --- |
| `[r3_balance]` Trainer | `sampled_rows`、`tokens`、`sum_len_sq` | 箭头两边是重排前后。比较各 DP 最大值，再看 `train_tokens`，检查整批训练是否仍然均衡 |
| `[r3_balance]` 节点和 Worker | `node_slot`、`dps`、`host`、`sampled_lengths`、`pad_rows`、`pad_tokens` | 节点摘要只计真实行。实际前向 token 数还要加上补行。每个 DP 只统计一次，避免重复累加 TP/CP 副本 |
| `[r3_profile]` | `forward_only`、`micro`、`lengths`、`sum_len_sq` | 对齐抽样前向和正常训练的微批次。相同 micro-batch 数仍可能有不同的序列长度分布 |
| `[r3_profile]` | `ep`、`expert_calls`、`expert_rows`、`max_layer_rows` | 统计本 rank 在原始前向中各层专家模块收到的分派行数，可能含容量填充。一个 token 可路由到多个专家。若 hook 未命中，`expert_calls=0` 无法证明专家空闲 |
| `[r3_profile]` | `cpu_forward_ms`、`cuda_forward_ms`、`cpu_tail_ms`、`cuda_tail_ms` | forward 覆盖前向调用。tail 从前向返回到下一次前向入口附近或调度结束，可能包含 loss、反向、同步及调度开销 |
| `[grad_trace]` | `begin`、`returned`、`current_stream_ready` | 对比进入和返回时间。CPU 返回时若当前流仍未完成，后续调用可能承担之前排队的等待 |

CUDA Event 只测记录事件所在流的时间间隔，包含等待和空闲。程序异步查询完成状态，日志可能延后出现，任务结束前尚未读取的事件可能缺失。不要把 CPU 时间和 CUDA 时间相加，也不要把 `tail` 直接当成纯 backward 时间。

## 如何验证收益

- **先看分配。** 检查真实抽样总量、每个 DP 的长度平方和、补行 token 数。若真实行已经均衡但耗时仍不均，继续比较专家分派量和微批次时间。
- **再看最慢的 rank。** 分开统计冷启动和稳定阶段，比较每次 native 前向的最大耗时、完整 Actor 更新时间和全局 step 时间。某个 rank 的同步耗时下降，也可能只是等待转移到了别处。
- **控制对照条件。** 与旧版本比较时保持抽样比例、随机种子和并行配置一致，核对真实样本数与补行量。测稳定吞吐时，两组都关闭详细计时。
- **单独核对低负载告警。** 本优化作用于 Actor 的抽样与训练分发。模型初始化、等待首批 rollout 和权重同步仍需单独计时，仅凭均衡日志无法推算平台的一小时平均负载率。

实现入口包括[抽样与分区](../../verl/trainer/ppo/logprob_decomposition.py)、[Worker 补行](../../verl/workers/engine_workers.py)、[逐微批次计时](../../verl/utils/megatron/r3_profile.py)和 [V1 回归测试](../../tests/trainer/ppo/v1/test_logprob_decomposition_on_cpu.py)。
