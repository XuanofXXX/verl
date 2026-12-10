# Qwen3.5 Math 单机 vLLM 消融与实训对照

## 12 月 4 日单机结果

[psx280vxrw45n801](https://mlp.sankuai.com/ml/#/job/psx280vxrw45n801) 在 8 张 A100 SXM4 80GB 上完成全部六组。脚本 23:16:49 结束，hope 返回 SUCCEEDED，更新时间 23:18:18。见[作业快照](../../output/1204_220815_vllm_ablation_psx280vxrw45n801)、[逐波结果和探针](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/results.jsonl)、[设备与版本](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/moe_provenance.json)。每波 512 个请求均生成 1024 token，共 524288 token。每种配置只跑一轮，不能把百分之一左右的差异当成稳定收益。

**下一轮优先验证 rollout TP2/DP4/EP8，每引擎 128，整机并发 512。** 保留路由返回与 drift，允许 custom AR，关闭 prefix，不加载候选 MoE 表。TP4/DP2/EP8 每引擎 256 作对照。仅布局有跨两个通信设置、两种输入长度都同向的吞吐收益。Actor 布局独立固定。

### 整机吞吐

短、长输入分别为 144、8192 token。整波含 prefill 和客户端开销，公共 decode 只取所有请求都有首 token 且尚无请求结束的时间段。吞吐单位为整机输出 token/s。末首指从提交到最后一个请求收到首 token。KV 是每个 DP 引擎启动时报告的百万 token 数。

| case 日志 | 短整波 | 长整波 | 短公共 decode | 长公共 decode | 长末首秒 | 长公共秒 | 长整波秒 | KV/引擎 | 每 rank 新增 custom AR 调用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [tp4_nccl](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/tp4_nccl.log) | 15621 | 5544 | 16858 | 11570 | 51.52 | 40.62 | 94.56 | 5.819 | 0 |
| [tp4_custom](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/tp4_custom.log) | 15929 | 5619 | 16924 | 11629 | 50.28 | 40.44 | 93.30 | 5.821 | 2049 |
| [tp2_nccl](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/tp2_nccl.log) | 17071 | 6666 | 18668 | 15136 | 44.11 | 32.82 | 78.65 | 5.224 | 0 |
| [tp2_custom](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/tp2_custom.log) | 17304 | 6598 | 17296 | 15150 | 44.02 | 32.79 | 79.46 | 5.450 | 2048–2049 |
| [tp4_prefix](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/tp4_prefix.log) | 16056 | 5544 | 17268 | 11774 | 50.90 | 39.90 | 94.57 | 5.786 | 2049–2050 |
| [tp4_tuned](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/tp4_tuned.log) | 15985 | 5628 | 17032 | 11895 | 50.47 | 39.54 | 93.15 | 5.821 | 2048–2049 |

- **布局收益来自两个阶段。** 允许 custom AR 时，TP2 相比 TP4 短、长整波分别快 8.6%、17.4%，长公共 decode 快 30.3%。长整波从 93.30 降至 79.46 秒，其中末首提前 6.26 秒，末首到结束缩短约 7.58 秒。禁用 custom AR 时短、长整波仍快 9.3%、20.2%，长公共 decode 快 30.8%。改变 TP 的同时也改变了 DP 和每引擎负载，不能把收益全归到通信。长输入比短输入更能区分布局。
- **custom AR 确实被调用。** 对每个日志按 EP rank 配对预热后和测量结束的 Q35_PROBE，8 个 rank 都有两次快照。表中为两波合计的 Python 调用差值范围，新增均为 eager。CUDA Graph 回放不会重复进入探针。TP4 开启后短、长整波变化 +2.0%、+1.4%，TP2 为 +1.4%、−1.0%。TP2 长公共 decode 两者只差约 0.1%。没有充分理由按这一次的长波名次强制关闭 custom AR。
- **prefix 与选参的端到端差异很小。** 相对 tp4_custom，prefix 短、长整波为 +0.8%、−1.3%，tuned 为 +0.36%、+0.16%。prefix 同时切换 Mamba 缓存模式。日志没有可用的逐波命中率，不能把输入重复率当成实测命中率。
- **容量值得在实训验证。** 按报告容量乘 DP，tp2_custom 约 2180 万 token，tp4_custom 约 1164 万。同样 512 请求即使全部到 16k 回答，均分后 TP2 每引擎约 210 万，TP4 约 419 万，尚未计 prompt、分块和负载偏斜。单机长波只到约 9k，日志未见抢占计数，无法代替 16k 实训。公共 decode 是客户端收包速率，短波 TP2 两种通信设置的公共窗口不同，不能只看这个指标。

### 为什么单卡 MoE 选参没有明显提高整机速度

[默认组使用内置配置](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/tp4_custom.log#L138)，[选参组实际读取 A100 文件](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/tp4_tuned.log#L135)。8 个 M 均为正式测量，每个初筛 33 项。下表为独立均匀和偏斜路由复测的平均微秒。所有入选项两次相对 L2 误差均为 0，仅代表本次测试输入。A800 文件是未验证的别名。

| M 与原始记录 | 默认 µs | 入选 µs | 耗时下降 |
|---:|---:|---:|---:|
| [32](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/m32.json) | 112.20 | 90.48 | 19.4% |
| [64](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/m64.json) | 128.92 | 116.58 | 9.6% |
| [128](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/m128.json) | 149.83 | 129.04 | 13.9% |
| [256](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/m256.json) | 187.00 | 158.78 | 15.1% |
| [384](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/m384.json) | 213.52 | 178.21 | 16.5% |
| [512](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/m512.json) | 233.73 | 190.96 | 18.3% |
| [768](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/m768.json) | 303.01 | 208.31 | 31.3% |
| [1024](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/m1024.json) | 320.34 | 239.05 | 25.4% |

tp4_tuned 的一个 rank 在两次探针间新增 4320 次 Python 选参，其中 4080 次为 M=40960。tp2_custom 对应为 2160 次中的 2000 次 M=81920。两者均远超最大实测 M=1024。[合并脚本](../../output/1204_220815_vllm_ablation_psx280vxrw45n801/tune_vllm_moe.py#L143)在 M=20480 放入默认配置，按最近 M 选择时这些大形状仍使用默认参数。tp4_tuned 的 M=512 在预热后已经出现 320 次，之后计数没有增加。图回放可能继续执行捕获时选定的 kernel，因此这些次数不能代表 GPU 时间占比，也不能据此断言 decode 没有使用新表。长公共 decode 仅提高 2.3%。下一轮若继续选参，先在 TP2 上用 GPU 时间线区分大 prefill、图内 decode 和通信耗时，再决定是否扩展 M。暂不将该表设为训练默认。

## 实训更新到共同第 9 步

旧作业均为 rollout TP4/DP2、每引擎 384、prefix 开、custom AR 禁用、DAPO 过滤开启。排除首步，统计 2–9 步。混合组按每步 32 乘对错混合率求和，再除以整步累计小时数。staleness 和 drift 为等步平均。抢占按相邻换权结束划窗。

| 指标 | [普通第 9 步](../../output/1204_194632_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpoa2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx2418xrw45n801/log_rank0.log#L28484) | [R3 第 9 步](../../output/1204_194503_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpo_R3a2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx243uxrw45n801/log_rank0.log#L82319) |
|---|---:|---:|
| 平均整步秒 | 1268 | 1264 |
| 等采样 gen 占累计时间 | 62.9% | 65.8% |
| 平均 old + Actor 秒 | 357 | 322 |
| 平均换权秒 | 112 | 110 |
| 过滤组 / 入训混合组 | 253 / 237 | 245 / 236 |
| 混合组/小时 | 84.10 | 83.99 |
| trajectory staleness | 0.345 | 0.498 |
| routing drift exact match | 67.39% | 77.62% |
| routing drift overlap | 95.12% | 97.06% |

[普通](../../output/1204_194632_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpoa2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx2418xrw45n801/rollout.log)和 [R3](../../output/1204_194503_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpo_R3a2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx243uxrw45n801/rollout.log) 仅第 2 步记录 112 和 329 次抢占，第 3–9 步均未记录抢占。仅看第 5–9 步，gen 仍占 64.4% 和 66.0%，混合组/小时为 82.7 和 83.9。**即使没有持续抢占，样本供给仍限制训练。** 两组整体速度接近，R3 路由一致率较高，同时样本更旧。old 预计算、分解采样等也不同，不能由此推断最终奖励或单独的 replay 成本。

### 实训对照怎么做

1. 先在同型号机器上固定一个训练入口、数据、Actor 并行、预取、过滤和路由采集，对照 TP4/DP2×256 与 TP2/DP4×128。两边 EP8、prefix 关、允许 custom AR、无选参表。用同样数量的完整非首步，比较混合组/小时、gen、抢占、换权、staleness 和 drift。再决定是否加 rollout 机器。不要把公共 decode 提升 30% 直接当成整步加速。
2. 当前两个 nsys 入口均显式关闭 FILTER_GROUPS_ENABLE，共用脚本默认 Actor TP1。旧作业过滤开启且 Actor TP2。直接拿新旧整步相减会混入采样量和训练布局变化。若要延续旧口径，在两侧同时恢复相同过滤和 Actor 设置。若保留关闭过滤，同时报告每小时混合组和验证奖励，避免只看 step/s。
3. 单机使用 A100，旧训练为 A800。推理并行变化还会改变路由返回、换权和引擎调度成本。保留普通 disabled 和 R3 两个 Actor replay 模式，两者都继续采集路由和漂移。尚未在训练中验证 TP2 的收益。

两个入口均已通过下列本地配置检查。解析后的 rollout 为 TP2/DP4/EP8、每引擎 128，Actor 的 drift 和 rollout 的路由返回均开启。该命令只解析配置。脚本内部固定了 ROLLOUT_MAX_NUM_SEQS=256，故用最后的 Hydra 参数覆盖。远程提交时应将同等设置写入实际运行的入口。

```bash
for mode in 16k R3_16k; do
    ROLLOUT_TP=2 ROLLOUT_DP=4 bash "scripts/hope/math/qwen35/nsys/nsys_math_grpo_a2r1_${mode}.sh" \
        --check actor_rollout_ref.rollout.max_num_seqs=128
done
```

## 早期对照与复核方法

下列第 2–4 步和候选假设保留作历史依据。最新结论以上方第 2–9 步及单机实测为准。

### 先用实训第 2–4 步建立对照

以下是旧 A2R1 实训，均为 TP4/DP2/EP8、每引擎 384、prefix 开、custom AR 禁用。排除冷启动，在两组相同的三个完整步上比较。gen 包含 V1 等待采样。抢占按相邻两次权重同步结束的 UNPAUSED 日志划窗，累加两个引擎的 Preemptions 事件数，边界精度受日志间隔限制。

| 作业与步 | 整步秒 | gen 秒 | old + Actor 秒 | 过滤组 | 入训对错混合组 | 抢占 |
|---|---:|---:|---:|---:|---:|---:|
| [普通 2](../../output/1204_194632_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpoa2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx2418xrw45n801/log_rank0.log#L10494) | 1475 | 981 | 376 | 32 | 29 | 112 |
| [普通 3](../../output/1204_194632_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpoa2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx2418xrw45n801/log_rank0.log#L13024) | 974 | 493 | 366 | 32 | 32 | 0 |
| [普通 4](../../output/1204_194632_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpoa2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx2418xrw45n801/log_rank0.log#L15531) | 1252 | 760 | 379 | 32 | 28 | 0 |
| [R3 2](../../output/1204_194503_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpo_R3a2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx243uxrw45n801/log_rank0.log#L22857) | 1678 | 1211 | 346 | 32 | 29 | 329 |
| [R3 3](../../output/1204_194503_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpo_R3a2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx243uxrw45n801/log_rank0.log#L31153) | 780 | 374 | 304 | 24 | 32 | 0 |
| [R3 4](../../output/1204_194503_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpo_R3a2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx243uxrw45n801/log_rank0.log#L40000) | 1349 | 905 | 327 | 32 | 28 | 0 |

- **主要等待仍在采样。** 普通累计 3701 秒，gen 占 60.4%。R3 累计 3808 秒，gen 占 65.4%。从[普通引擎日志](../../output/1204_194632_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpoa2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx2418xrw45n801/rollout.log#L463)和 [R3 引擎日志](../../output/1204_194503_nsys_math_grpo_a2r1_R3_16k_qwen35_35b_a3b_grpo_R3a2r1_tp2cp2ep8_pl4rl16_ut0.9_g24_psx243uxrw45n801/rollout.log#L535)可见，第 3、4 步均未记录抢占。第 4 步又比第 3 步慢 278 和 569 秒，其中 gen 分别增加 267 和 531 秒。降低并发可以测试抢占成本，但不能据此预期消除主要等待。
- **合并后速度接近。** 两组各入训 96 组，其中 89 组有对错差异。用混合组总数除以整步累计小时数，普通为 86.6 组/小时，R3 为 84.1，差约 2.8%。只看第 2 步会放大差距。平均 trajectory staleness 为 0.503 和 0.687。R3 少过滤 8 组且 old 预计算方式不同，三个异步步的结果不足以估计 replay 的净开销。混合组吞吐也不能替代最终奖励。
- **两组都已记录 routing drift。** 第 2–4 步 `routing_drift/exact_match_acc` 普通为 67.30%–67.74%，R3 为 77.32%–77.84%。对应 `overlap_ratio` 为 95.11%–95.18% 和 97.02%–97.09%。后续沿用相同字段对照，单机 bench 返回路由但没有 Actor 侧配对，无法单独计算训练漂移。

### 单机结果的判读边界

用当前默认 Math 数据和 [bench 的 prompts](../../scripts/hope/math/qwen35/nsys/bench_vllm.py) 本地重建了 512 条输入。截到 144 token 后有 220 种前缀，截到 528 后有 505 种，1056 后 510 种，2112 后全部不同。按旧训练日志的 528-token 块计算，短波连一个完整块都放不下。长波每条有 15 个完整块，对每个块边界按从头到该处的完整 token 前缀去重，7680 个块中仅 10 个重复，约 0.13%。这是跨 DP 合并且忽略调度时序的样本内重复比例，本次 prefix 日志确认块长为 528，未取得命中率。prefix 对照会同时改变 Mamba 缓存模式，观察到的差异不能全部归因于命中。该样本也不代表长共享前缀的任务。

固定 512 并发时，长波最多约 472 万个在途 token，TP4/DP2 均分约 236 万/引擎，明显低于旧实训的 552–574 万容量。该波即使零抢占也不能验证 384 并发、16k 续生成的安全余量。比较 TP 和 AR 时一起看整波、公共 decode 窗口与最后首 token 到达时间。短波预热使用相同输入，不能直接作为冷缓存结果。

## 复核单机原始结果

以下命令都从 verl 仓库根目录执行。

```bash
job=psx280vxrw45n801
hope status --appid="$job" --nocache
ls -dt output/*"$job"
```

以下命令可核对输出、配置来源和探针。

```bash
out=$(ls -dt output/*psx280vxrw45n801 | head -1)
if [[ -n "$out" ]]; then
    ls -lh "$out"
    tail -40 "$out/log_rank0.log"
    grep -nEH 'Traceback|OutOfMemory|Error:|failed|Using configuration from|Using default MoE config|GPU KV cache size|Preemptions:' "$out"/*.log | tail -60
    grep -h 'Q35_PROBE' "$out"/tp*.log | tail -4
fi
```

这段汇总允许部分结果缺失。没有公共 decode 窗口时保留空值。

```bash
.venv/bin/python - "$out" <<'PY'
import json, sys
from pathlib import Path
assert sys.argv[1], "尚无输出目录"
p = Path(sys.argv[1])
for f in sorted(p.glob("m[0-9]*.json"), key=lambda x: int(x.stem[1:])):
    r = json.loads(f.read_text())
    print("MoE", r["device"], r["m"], "default/selected us",
          round(r["default_us"], 2), round(r["selected_us"], 2), "speedup", round(r["speedup"], 3))
f = p / "results.jsonl"
for line in f.read_text().splitlines() if f.exists() else []:
    r = json.loads(line)
    if r["event"] == "measurement":
        print(r["case"], r["wave"], {k: round(r[k], 2) if r[k] is not None else None
              for k in ("output_tok_s", "overlap_decode_tok_s", "overlap_s", "last_first_token_s", "seconds")})
    if r["event"] == "probe_after":
        for w in r["workers"]:
            print(r["case"], "rank", w["rank"], "ready", w["custom_ready"],
                  "launches including graph capture", sum(w["custom_launches"].values()))
PY
```

## 为什么做这组实验

见[两组训练的原始计时、样本组和抢占](2026-12-04-a2r1-nsys.md#预取降到四批后为什么仍慢)。目标是先确认单机 rollout 的优化空间，再决定是否从 A2R1 增至 A2R2。

| A2R1 第 2 步 | 普通 psx2418xrw45n801 | R3 psx243uxrw45n801 |
|---|---:|---:|
| 整步 | 1475 s | 1678 s |
| gen 含等组 | 981 s，67% | 1211 s，72% |
| Actor 更新 | 234 s | 252 s |
| 对应采样窗口内两引擎抢占事件 | 112 | 329 |
| 首小时每引擎输出 token/s | 6167 | 6087 |

第 2 步两组各消费 32 组，另过滤 32 组，每组 16 条。第 2 步两组均过滤 29 组全错、3 组全对，入训 32 组中只有 29 组对错混合。回答平均约 14.3k token。被过滤长度未知。按等长估算，每步约需 1467 万生成 token。降低预取后队列缩短，生成吞吐基本不变。日志中两份 GPU util 各只覆盖本机 8 卡，且监控角色不同。

原作业运行 vLLM 0.29.0，BF16，TP4 DP2 EP8，AgRs，FLASH_ATTN，TritonExperts，CUDA Graph 和 chunked prefill 已开启。每引擎并发 384，token budget 20480，显存比例 0.9。普通和 R3 都收集专家路由。以下三条是要验证的假设。

- 两组第 2–4 步的 prefix 命中日志均显示 0.0%。平均题面约 140 token，混合注意力 block 为 528 token。开启缓存时 Mamba 为 align，关闭时本地引擎解析为 none。单机实测见文首。
- 模板显式禁用了 custom all-reduce。开启后仍可能受拓扑、消息大小或其他通信实现影响。TP2 DP4 也会改变通信、权重和 KV 分布。
- 两组 A800 日志均提示缺少 E=32、N=512 的专用 MoE 配置。训练侧 FLA 的 full 配置不能替代 vLLM 推理侧选参。

## 已修改的三机训练入口

[普通 GRPO](../../scripts/hope/math/qwen35/nsys/nsys_math_grpo_a2r1_16k.sh) 和 [R3](../../scripts/hope/math/qwen35/nsys/nsys_math_grpo_a2r1_R3_16k.sh) 均保留预取 4 和脚本已有的每引擎并发 256。两者默认关闭 prefix caching，允许 custom all-reduce。修复了独立运行时 TRAINER_MODE 尚未设置的问题。普通 Actor replay 仍为 disabled，R3 仍为 R3。**用户明确要求两组都保留路由采集和 drift 指标。**

| 开关 | 当前行为 |
|---|---|
| ROLLOUT_PREFIX_CACHING | 默认 false，可设 true 回退 |
| ROLLOUT_DISABLE_CUSTOM_ALL_REDUCE | 默认 false，设 true 可恢复禁用 |
| ENABLE_ROLLOUT_ROUTING_REPLAY、ENABLE_ROUTING_DRIFT_METRIC | 两个入口均显式设 true |
| VLLM_TUNED_CONFIG_FOLDER | 可选共享目录，通过 Ray runtime_env 传递。默认不加载实验配置 |

两个入口均通过 `bash 脚本 --check`，包括指定选参目录的解析测试。核对 actor_rollout_ref.rollout 和 Actor 的 drift 字段，避免误读其他子配置。共享模板未改。若之后通过 run_afo 提交，需确保希望使用的环境变量在远端脚本内生效，不能只依赖提交端 shell。

## 单机作业实际做什么

提交命令已执行一次。

```bash
run_afo scripts/hope/math/qwen35/nsys/run_vllm_ablation.sh 1
```

[启动脚本](../../scripts/hope/math/qwen35/nsys/run_vllm_ablation.sh)先并行选参，再串行启动独立引擎。作业在启动时从共享仓库复制脚本到输出目录，以该快照为准。详细实现见[选参](../../scripts/hope/math/qwen35/nsys/tune_vllm_moe.py)、[吞吐测试](../../scripts/hope/math/qwen35/nsys/bench_vllm.py)和[通信探针](../../scripts/hope/math/qwen35/nsys/q35_worker_probe.py)。

| case | TP / DP | 每引擎并发 | 允许 custom AR | prefix | MoE |
|---|---|---:|---|---|---|
| tp4_nccl | 4 / 2 | 256 | 否 | 关 | 默认 |
| tp4_custom | 4 / 2 | 256 | 是 | 关 | 默认 |
| tp2_nccl | 2 / 4 | 128 | 否 | 关 | 默认 |
| tp2_custom | 2 / 4 | 128 | 是 | 关 | 默认 |
| tp4_prefix | 4 / 2 | 256 | 是 | 开 | 默认 |
| tp4_tuned | 4 / 2 | 256 | 是 | 关 | 选参成功后运行 |

固定 EP8、整机 512 请求，加载真实 Qwen3.5-35B-A3B 权重。使用普通作业 rollout_data 的真实 Math 输入与回答拼接，选 512 个不同的 8192-token 上下文。可用 MATH_SAMPLES 指向同格式文件或目录。先预热，随后分别取 144 和 8192 token 输入，各强制生成 1024 token。保留路由返回，按请求编号均分 DP。没有训练、奖励过滤、换权或完整 16k 长尾。每个场景只测一轮，小差异需要复测。

- `output_tok_s` 为整机输出 token 除以整波墙钟时间，包含 prefill 和客户端开销。不要再乘 DP。
- `overlap_decode_tok_s` 只统计所有请求均已首 token、尚无请求结束的公共区间。区间不足 1 秒返回空值。结合 overlap_s 判断稳定性。长输入要一起看 last_first_token_s。
- 同一布局的 custom 与 nccl 对照通信开关，同一开关比较 TP2 和 TP4。prefix、tuned 都与 tp4_custom 比。nccl 标签表示禁用 vLLM custom AR，不能保证所有通信都走 NCCL。
- `custom_ready` 只表示 communicator 可用。`custom_launches` 按 eager 或 capture 和消息字节计数。比较预热后和测量后快照。CUDA Graph 回放不会再次进入 Python，capture 计数不能换算成逐步调用次数。AsyncLLM 的 RPC 只返回第一组 DP，其他 rank 查各 case 的 Q35_PROBE 日志。moe_m 同样仅代表经过 Python 配置选择的形状。
- 作业没有单独扫描 384 并发、8192 batched-token budget、max_model_len 或其他 all-to-all backend。不要把这些建议当作结果。

## MoE 选参与 A100 / A800 复用

单卡 BF16 fused_experts，hidden=2048，256 个全局专家，EP8 后每卡 32 个，N=512，top-k=8。按 M=32、64、128、256、384、512、768、1024 分给 8 张 GPU。M 表示进入 kernel 的 token 行数，可能经历 DP gather。用随机权重及模拟路由，按 CUDA Graph 时间初筛，再用独立均匀和偏斜路由复测。相对 L2 误差需小于 0.01，平均耗时至少降低 3% 且任一复测分布退化不超过 5% 才替换默认值。检查 m*.json 的 screen、validation、selected，确认基准有效。vLLM 按最近 M 取配置，极小 batch 和大 prefill 额外设置默认锚点。

无法指定 A800 时，可以复用同属 SM80 的 A100 SXM4 80GB 单卡 BF16 参数。两者互联不同，跨卡通信和整机吞吐仍需分别验证。合并脚本在本次作业的 tuned 目录保留原设备文件，给另一型号建相对软链接，已有另一型号文件则不覆盖。moe_provenance.json 区分实测来源与未验证别名。仅针对这两个型号和这个 E/N，未改 site-packages。

本次作业已生成别名，无需重新合并。下列命令仅供需要重新生成配置时使用。合并会重写源型号配置，先核对输出目录。

```bash
d=scripts/hope/math/qwen35/nsys
.venv/bin/python "$d/tune_vllm_moe.py" "$out" --merge
ls -l "$out/tuned"
grep 'Using configuration from' "$out/tp4_tuned.log"
VLLM_TUNED_CONFIG_FOLDER="$(realpath "$out/tuned")" bash "$d/nsys_math_grpo_a2r1_R3_16k.sh" --check
```

本地已验证 A100 上 M=512 的小规模 GPU 冒烟、vLLM 按 A800 文件名读取测试表、已有同目录原生文件不被覆盖、512 个不同上下文可构造、两种布局的引擎配置解析、模拟请求计数和静态检查。**模拟吞吐和冒烟数字不能作为正式选参结果。** 未自动把候选表用于训练。
