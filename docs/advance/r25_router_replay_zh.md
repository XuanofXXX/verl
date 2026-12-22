# V1 Megatron R2.5 路由

在 Qwen3.5 Math Muon 64BS 的 [TIS 实验脚本](../../scripts/hope/qwen35/math_grpo_a2r2_muon_64bs_R25.sh)中，默认启用 R2.5、margin 0.1 和独立选择。以下命令只检查启动配置。

```bash
bash scripts/hope/qwen35/math_grpo_a2r2_muon_64bs_R25.sh --check
ROUTING_REPLAY_LOCK_OLD=true ROUTING_REPLAY_MARGIN=0.05 \
  bash scripts/hope/qwen35/math_grpo_a2r2_muon_64bs_R25.sh --check
```

其他使用共享模板的 V1 脚本可设置 `ROUTING_REPLAY_MODE=R2.5`、`ROUTING_REPLAY_MARGIN` 和 `ROUTING_REPLAY_LOCK_OLD`。对应的 Hydra 字段位于 `actor_rollout_ref.actor.megatron.router_replay` 下，分别为 `mode`、`margin` 和 `lock_old`。打开 rollout 路由采集并关闭 bypass。

## 选择与回放

对每层每个有效位置，给 rollout 选中的专家加上 `log1p(margin)` 的排序偏置，取 Top-K。实际 gate 权重始终从该次前向未加偏置的分数计算。margin 为非负有限数，仅支持无分组的 softmax router。0.1 对应排序时将 rollout 专家的相对权重乘以 1.1。缺失路由的占位行沿用原生选择。

| lock_old | Old | New | margin 为 0 |
| --- | --- | --- | --- |
| false | 加偏置选专家 | 在当前隐状态上重新加偏置选专家 | 原生选择 |
| true | 加偏置选专家并记录 | 复用 old 选出的 ID，重新计算 gate 权重 | R2 选择 |

逐层输入受前面各层选择的影响。原生 Top-K 指当前层在同一输入上的无偏置选择。两种方式各需一次 old 评分和每次更新一次 new 训练前向。激活重计算复用实际训练前向的 ID。锁定模式额外保存 `r25_old_experts`，更新时从 TransferQueue 取回它，保留原始 rollout 路由用于独立分析。需要严格复现 R3 时直接使用 R3。

## 指标

打开 `ENABLE_ROUTING_DRIFT_METRIC=true` 后，old 在 `r2_5/old_*` 下记录下表各项，独立选择时 new 也在 `r2_5/*` 下记录。按有效的层和 token 位置统计，包含影响响应的 prompt 位置。锁定时只在 old 阶段做路由选择对比，不上报 new 与 rollout 的漂移或 native old/new 漂移。

| 后缀 | 含义 |
| --- | --- |
| rollout_retention_rate | 最终专家中属于 rollout Top-K 的比例 |
| expert_overlap | 最终专家中属于本层原生 Top-K 的比例 |
| native_override_rate | 最终专家集合与本层原生集合不同的位置比例 |
| routing_regret | 本层原生 Top-K 的原始 logit 总和减去最终集合的原始 logit 总和，按位置取均值 |

以上四项直接复用 router 输出。

## 可选的纯 R3 对照

上述 Math R25 实验脚本默认每步记录 [R3 分解](r3_logprob_decomposition_zh.md)。通用配置仍默认关闭。与全层 R3 和原生路由一样，两种锁定设置都从实际训练路径 $z^\star$ 取 $a$，从训练实际使用的 old 前向取 $u$。

| 分数 | Old 权重 | New 权重 |
| --- | --- | --- |
| 正常 R2.5 训练路径 | $u$，正常 old log prob | $a$，训练前向 |
| 纯 rollout 路由 | $c$，额外只读前向 | $b$，额外只读前向 |

两次对照直接回放 rollout 专家 ID，跳过 margin 和 old 锁定。令 $d$ 为 rollout 原始 log prob，则 $a-d=(a-b)+(b-c)+(c-d)$。其中 `routing` 衡量 R2.5 相对严格 R3 还剩多少路由差异，`parameter` 固定 rollout 路由，`routing_old` 取 $u-c$。实际训练路径的 `policy_update_log_ratio` 为 $a-u=(a-b)+(b-c)-(u-c)$。全量概率比见 `policy_update_ratio`。TIS 和 IcePop 默认脚本配置满足 `token_flip/` 的统计条件，翻转方向为 R2.5 → 严格 R3。对照分数不进入 loss。

| `LOGPROB_DECOMPOSITION_INTERVAL` | 前向开销 |
| --- | --- |
| `0` | 关闭对照，正常 old 评分和每次 new 更新各一次前向 |
| `1` | 每步观测，old 和 new 各额外一次纯 R3 前向 |
| `N > 1` | 每 N 个全局步观测，其余步保持正常成本 |

观测步的对照覆盖整批。`LOGPROB_DECOMPOSITION_SAMPLE_FRACTION` 控制分解中的轨迹抽样，调低它不会减少这两次前向。锁定模式只在观测步为更新额外读取原始 rollout 路由。异步下额外耗时可能改变样本到达顺序。
