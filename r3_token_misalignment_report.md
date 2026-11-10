# R3 Router Replay 导致 Actor 前向 log-prob 错位 — Bug 调查报告

> 调查时间：2026-07-20 ~ 2026-07-22
> 仓库：`verl-project/verl`，分支 `my-changes-backup`
> 模型：Qwen3-30B-A3B-Instruct-2507（MoE，128 expert，top-k=8，48 层全 MoE）
> 框架：megatron actor + vLLM rollout，R3 router replay

---

## 1. 现象

同一个模型、同一份数据、同一个初始权重，两个训练 run 的 **step 1**（actor=reference 同权重，理论上 KL≈0）指标天差地别：

| 指标（step 1） | DIR1 `router_replay=disabled` | DIR2 `router_replay=R3` |
|---|---|---|
| `actor/entropy` | **0.189** | 2.017 |
| `actor/kl_loss`（actor vs ref） | **0.0026** ✓ | 3.238 ✗ |
| `rollout_actor_probs_pearson_corr`（actor ↔ vLLM） | **0.993** ✓ | 0.341 ✗ |
| `rollout_corr/training_ppl`（actor 自身 ppl） | **1.157** | 32.59 |
| `rollout_corr/rollout_ppl`（vLLM 自身 ppl） | 1.154 | 1.152 |
| `actor/pg_loss` | 0.006 | 0.155 |
| `actor/grad_norm` | 0.12 | 3.7 |

关键判据：**两个 run 的 vLLM rollout 侧 ppl 都是 1.15**（vLLM 对自己采样出的 token 平均给 ~87% 概率 → 真实 entropy ≈ 0.2 nats）。
- DIR1 的 actor ppl 1.157 ≈ rollout ppl 1.153，pearson 0.99，kl 0.0026 → **actor 前向是对的**。
- DIR2 的 actor ppl 飙到 32.6（是 rollout 的 28 倍），pearson 0.34，kl 3.0 → **actor 前向被打坏了**。

两者唯一实质差异：`actor.megatron.router_replay.mode`（disabled vs R3）。所以 **R3 把 actor 前向打坏了**。

---

## 2. R3 是什么，为什么需要它

GRPO/PPO 训练时，megatron actor 要在 vLLM 生成的 token 上重算 log-prob / entropy。MoE 模型里，**expert 路由取决于框架自己的实现**：megatron 前向时的 fresh routing 可能和 vLLM 生成时的 routing 不一致，造成 train/rollout 概率分布错位。

R3（Rollout Router Replay）的思路：在 vLLM rollout 时**捕获每个 token 选了哪些 expert**（`enable_return_routed_experts`，vLLM ≥ 0.22.0），在 megatron actor 前向时**把这些 expert id replay 进 TopK router**，让两者走同一条路由路径，消除 train/rollout 分歧。

数据流：

```
vLLM rollout
  └─ capture routed_experts [seq_len, 48层, topk=8]  (vllm_async_server.py:641-643)
     └─ 放进 DataProto (agent_loop.py:782-807)
        └─ left_right_2_no_padding 打包 (padding.py:73-81)
           └─ prepare_micro_batches 切微批 (engine/utils.py)
              └─ set_router_replay_data 把每层 routed_experts 喂进 router (router_replay_utils.py:342)
                 └─ REPLAY_FORWARD: scores.gather(1, target_topk_idx) (router_replay_patch.py:186)
```

---

## 3. 排查过程与验证

### 3.1 排除"vLLM IPC 把 routed_experts 弄坏"（用户自建假设）

repo 根目录 `r3_decode_bug_summary.md` 记录过一个 vLLM 0.24.0 在 R3+logprobs+async-mp 配置下 ZMQ IPC 编码畸形的 bug。但用户确认：**这次根本没开那条 IPC 路径，也从未报过 msgspec 错误**。排除。

### 3.2 排除"expert id 空间错位 / EP 不匹配"

怀疑过：vLLM EP=8、megatron EP=4，expert id 空间不一致导致 `gather` 越界。

**验证**（读 vLLM + megatron 源码）：
- vLLM 的 `GateLinear` 是 `ReplicatedLinear`（gate 输出 128，**EP 不分片 gate**），`base_router.py:268-270` 在 EPLB mapping **之前**捕获 topk_ids → 返回 **全局 id 0..127**。
- megatron 的 `Router.weight = [num_moe_experts=128, hidden]`，**EP 也不分片 gate**（`moe_layer.py:102` 的 `num_local_experts=32` 只分片 expert FFN 权重，不是 router）。
- `router_replay_patch.py:278` `logits.view(-1, num_moe_experts=128)`，`:186` `scores.gather(1, global_ids)` 在 `[tokens,128]` 上 gather 全局 id → **in-range，不需要 global→local remap**。

排除。expert id 内容是对的（后续诊断也确认 `min=0 max=127 uniq≈124`）。

### 3.3 加诊断桩，定位到"token 数对不上"

在三个位置加限流打印（rank0、限 3~8 次）：

| 位置 | 文件 | 打什么 |
|---|---|---|
| `set_router_replay_data` | `router_replay_utils.py:348` | routed_experts 打包后形状、min/max/uniq、per-sample seqlens、sum_seqlens |
| `REPLAY_FORWARD` | `router_replay_patch.py:190` | replay token 数 vs forward token 数、diff、overlap |
| `fused_forward preprocess` | `model_forward_fused.py:159` | forward 侧 input_ids 的 per-sample 有效长度、rmpad 总数 |

**第一次复现**（run `0720_234243`，TP=2）直接崩在 `scores.gather`：

```
RuntimeError: The size of tensor a (3276) must match the size of tensor b (3278) at dim 0
```

→ replay 侧 3276 token，forward 侧 3278 token，**差 2**。把诊断的 overlap 计算加 guard（token 数不等时跳过、不崩），重跑。

**第二次复现**（run `0721_151505`，TP=2，g16，没崩）：

```
set_replay:  n_samples=5  seqlens=[619,811,1089,1432,2406]  sum=6357
             post_pack_shape=[3180, 8]      ← replay 侧 per SP rank = 3180
fwd_preprocess: rmpad_shape=[1, 6186]       ← forward 侧总数 6186（=6357有效+对齐pad，per rank 3093）
replay_fwd:  top_idx[0]=3180  scores[0]=3182  diff=2   ← router 处 token 数差 2
```

step 1 指标：entropy 2.52、pearson 0.29、training_ppl 41.0、rollout_ppl 1.15 —— 症状复现，且没崩（`gather` 允许 index 比 input 短，silently 取前 N 行）。

### 3.4 确认差值来源：逐 microbatch 比对

`0721_151505` 三个 microbatch 的 `set_replay` vs `fwd_preprocess`：

| microbatch | routed_experts per-sample seqlens | sum_rte | input_ids per-sample | sum_input | gap |
|---|---|---|---|---|---|
| mb1 (n=4) | [689,884,1225,3383] | 6181 | [690,885,1226,3384] | 6185 | **+4** |
| mb2 (n=5) | [679,898,1283,1710,1817] | 6387 | [680,899,1284,1711,1818] | 6392 | **+5** |
| mb3 (n=5) | [685,892,1198,1658,1952] | 6385 | [686,893,1199,1659,1953] | 6390 | **+5** |

**规律：input_ids 的每个 sample 都比 routed_experts 多 1 个 token**（gap = sample 数）。再各自 pad 到 2 的倍数（TP=2 的对齐）后，每 sample 边界错位 1 → 全局 token 移位累积 → 越往后 token 越偏。

### 3.5 单样本验证（run `0721_230242`，DAPO，n_samples=1）

```
set_replay:    n_samples=1  seqlens=[4266]  sum=4266
fwd_preprocess: input_ids_per_sample=[4267]  sum=4267
replay_fwd:    top_idx[0]=2133  scores[0]=2134  diff=1
```

n_samples=1 时 gap=1 → **就是每个 sample 差 1**，不是累加副作用。但同一 run 里也观察到 gap=0 的 microbatch（`replay=4268 input_ids=4268`），说明**不是恒差 1**，取决于最后一个 response token 的类型（EOS / 到长度上限）。

### 3.6 定位到 vLLM 的 routing 捕获机制

读 vLLM `v1/core/sched/scheduler.py:1616-1654`：

```python
# decode 分支：Normal decode: token(s) at the END.
routed_experts = routing_data[end - len(new_token_ids) : end]
```

vLLM 每生成 1 个 token，捕获的是**这次 forward 的输入位置**的 routing：
- decode 第 t 步：输入 = 第 t−1 个 token → 捕获**位置 t−1** 的 routing → 采样出第 t 个 token。
- 最后一步：输入 = 第 T−1 个 token，捕获位置 T−1 的 routing，输出第 T 个 token（最终 token）。
- **第 T 个 token 从没当过 forward 输入** → 它的 routing 没被捕获。

所以 `routed_experts` 每 sample = 位置 0..T−1 = **prompt + (response − 1)**，比 `input_ids`（= prompt + response）少最后 1 个 token。这和实测的 gap=1 完全吻合。

> 注：起初怀疑过"routed_experts 每 sample 少最后 token"会不会只影响 1 个 token、不至于 pearson 0.34。实测推翻了这个乐观判断——因为 per-sample 少 1，打包后**每个 sample 边界都错位 1**，错位累积，几乎全 token 的路由都套错 → pearson 0.34、ppl 40×。

### 3.7 一个中途被推翻的错误假设（记录以防重蹈）

调查中期一度怀疑过"veomni 引擎有 prompt-token mask（`torch.where(mask, target, native)`），megatron 没移植这个 mask → prompt 零占位被 replay 成 expert 0"。多 agent 交叉验证 + 实测后确认：
- verl 从不设 `sampling_params.routed_experts_prompt_start`，vLLM **返回完整 prompt+response routing**，prompt 位置不是零占位（`has_ragged_idx=True`、`min=0 max=127` 都正常）。
- veomni 的 prompt-mask 是**另一码事**（R3 在 veomni 里确实需要，但针对的是不同的 padding 占位问题），不是本 bug 的根因。
- 本 bug 是 **routed_experts 每 sample 末尾少 1 个 token**，不是 prompt 侧的问题。

---

## 4. 根因

**vLLM 的 `enable_return_routed_experts` 不会为「最后生成的那个 response token」捕获 routing**（该 token 只被采样、从未当过 forward 输入）。于是 `routed_experts` 每 sample 比 `input_ids` 少 1 行。

megatron actor 前向时：
- `input_ids` 打包后总 token 数 = `prompt + response`（含最后 token）。
- `routed_experts` 打包后总 token 数 = `prompt + (response − 1)`。
- 两者**逐 sample 差 1**，打包后 per-sample 边界错位 1，错位向后续 token 累积。
- `set_router_replay_data` 把错位的 routed_experts 喂进每层 router → REPLAY_FORWARD 把 vLLM 给 token i 的 routing 套到 forward 的 token j（i≠j）上 → 隐藏状态错 → logits 变平/错 → pearson 0.34、ppl 32~40×、entropy 2.0、kl 3.0。
- TP=2、差值小（diff=1~2）时不崩（`gather` 允许 index 更短），只是取了错位的行；TP 和 batch 凑到差 2 且 gather 广播时（run `0720_234243`）会直接崩。

**为什么 disabled 不受影响**：disabled 不消费 `routed_experts`，megatron 用自己的 fresh routing，和 vLLM 各算各的、恰好对齐（pearson 0.99）。

---

## 5. 证据汇总

| 证据 | 来源 | 含义 |
|---|---|---|
| DIR1 pearson 0.99 / kl 0.0026 / entropy 0.19；DIR2 pearson 0.34 / kl 3.0 / entropy 2.0 | tensorboard | R3 是唯一变量，打坏 actor 前向 |
| `RuntimeError: size a(3276) vs b(3278)` | run 0720_234243 | replay token 数 ≠ forward token 数 |
| `replay_fwd: tok_match=False diff=2` | run 0721_151505 | router 处 token 数差 2，没崩但取错位行 |
| `set_replay sum_seqlens` vs `fwd_preprocess sum_input` 逐 mb 差 = sample 数 | run 0721_151505 | 每 sample 差 1 |
| n_samples=1 gap=1 | run 0721_230242 | 确认是 per-sample 差 1，非累加 |
| vLLM `routing_data[end-len:end]` 只记被 forward 的输入位置 | `vllm/v1/core/sched/scheduler.py:1654` | 最后生成的 token 没被当输入，routing 漏捕获 |
| `min=0 max=127 uniq≈124` | 所有 run 诊断 | expert id 内容本身没坏，是 token 对齐问题 |

---

## 6. 结论

**R3 在 megatron actor 路径上失效，根因是 vLLM 捕获的 `routed_experts` 每个 sample 比实际 input_ids 少 1 个 token（最后生成的 response token），导致 replay 的 expert routing 和 actor 前向的 token 序列逐 sample 错位 1，错位累积后几乎所有 token 的路由都被套错。**

- 这不是 expert id 空间 / EP 分片问题（id 是全局的、gather in-range）。
- 这不是 IPC / 数据损坏问题（id 内容正常、结构正常、`_ragged_idx` 正常）。
- 这是 **vLLM 捕获语义与 verl 期望的 token 对齐不一致**：vLLM 只记被 forward 的位置，漏了每 sample 最后 1 个 token。

---

## 7. 修法建议（待定，需进一步确认最后 token 是否真的需要 routing）

### 7.1 数据侧补齐 + 末位 token 用 native 路由兜底（推荐）

1. **数据侧**（`agent_loop.py:795-807`）：组装 `routed_experts` 时，每 sample 末尾补 1 行 sentinel（如 -1），使 per-sample 长度 == `input_ids` 有效长度。这样两边打包后 token 数和边界完全一致。
2. **REPLAY_FORWARD**（`router_replay_patch.py:176-187`）：对 sentinel 行走 `torch.where(mask, target, native_topk)`，用 megatron 自己的路由兜底。每 sample 只有最后 1 个 token 走 native，影响极小，且这个 token 本来就没有真实 routing 可用。

### 7.2 让 vLLM 补捕获最后 token 的 routing（最干净，改 vLLM）

让 vLLM 在生成完最后一个 token 后再 forward 一次、捕获其 routing。工程量大、要改 vLLM 上游。

### 7.3 复用 forward 的 packed_seq_params（根治 plumbing）

`set_router_replay_data` 不自己 `preprocess_thd_engine` 重算布局，而是拿 forward 算好的 `packed_seq_params`（cu_seqlens / 每 sample padded 长度），按同一套布局取 routed_experts。需要把 packed_seq_params 从 forward 暴露到 replay 调用点。

### 7.4 待确认的关键问题

最后一个 response token 在 megatron actor 前向时**是否真的需要 routing**？
- 如果要算它的 logprob/entropy → 它需要 routing，要么用 native 兜底（7.1），要么让 vLLM 补捕获（7.2）。
- 如果 loss_mask 不含它（比如它是 EOS，loss 不计）→ 可以在 replay 侧直接按 `input_ids` 有效长度截断、两边对齐即可，不需要补 routing。

**下一步**：在 `agent_loop.py` 的 `rte_assemble` 诊断里加打 `last_resp_ids` / `stop_reason` / `response_mask` 末位，确认最后 token 的身份和是否计入 loss，再定具体修法。

---

## 8. 诊断桩清单（调试完需清理）

以下文件中 `# --- R3 diagnostic ---` / `# --- end R3 diagnostic ---` 之间的块，以及对应的模块级计数器：

- `verl/utils/megatron/router_replay_patch.py` — `_R3_FWD_CHK` + REPLAY_FORWARD 打印
- `verl/utils/megatron/router_replay_utils.py` — `_R3_SET_CHK` + set_router_replay_data 打印
- `verl/models/mcore/model_forward_fused.py` — `_R3_FWD_PRE_CHK` + fused forward preprocess 打印
- `verl/experimental/agent_loop/agent_loop.py` — `_R3_RTE_CHK` + rte_assemble 打印（待验证最后 token 身份）

清理：`grep -rn "R3-CHK\|_R3_.*_CHK" verl/` 定位，删诊断块 + 计数器行。
