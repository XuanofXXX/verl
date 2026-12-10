# A100 上离线选择 FLA 卷积反向配置

2026-12-04，Qwen3.5-35B-A3B，TP2 CP2，Triton 3.7.1。基于 [psx1um6xrw45n801 的真实训练时间线](../2026-12-04-a2r1-nsys.md)。只覆盖 causal_conv1d_bwd_kernel。未改训练默认设置。

## 4 张 A100 实测

用 [GPU 微基准](bench_gpu.py) 在 4–7 号卡分别运行 8192、11264、13568、16384 token。每卡测试有、无 initial_state 两个分支。合成 BF16 输入，B=1、D=4096、W=4、SiLU，两个变长片段，int32 累积长度。调用真实 FLA causal_conv1d_bwd，未运行分布式 CP 通信或完整模型。

| 分支 | 在线调优首次调用 | full 首次调用 | 在线调优热调用 | full 热调用 | default 热调用 |
|---|---:|---:|---:|---:|---:|
| 无 initial_state | 15.45 s | 5.92 s | 0.758 ms | 0.758 ms | 0.758 ms |
| 有 initial_state | 38.28 s | 11.47 s | 1.127 ms | 1.127 ms | 1.327 ms |

首次调用取两个独立空 Triton 缓存进程分别先运行在线调优和 full，均先测无状态，再测有状态。计时包含该函数内部的其他算子和必要编译，不含 Python 启动。热调用取在线调优先运行的进程，每项 45 次 CUDA event 计时，去掉前 5 次取中位数，再对四个长度平均。每个长度只在一张卡上跑，微小差异不应解读为稳定加速。

8 组中 full 均选中与在线调优相同的参数，dx、dw 和适用的 dh0 逐元素一致。统一 default 在有状态分支让整个卷积反向慢约 17.8%，单独 kernel 慢约 20.9%，且 dw 有 BF16 数值差异。建议先用 full。以下旧 trace 回算覆盖真实训练输入，与本次合成输入的统计口径不同。

[逐次结果](gpu_results.jsonl) 中 cold_full_first 和 cold_auto_first 分别以 full 和在线调优开头。每个进程中只可用该分支最先运行的模式比较首次成本。disabled 表示关闭 FLA 预置查表，Triton 仍会查自己的磁盘缓存。max_abs 相对同进程同分支的第一种模式，按 dx、dw、可选 dh0 排列。

## 原始训练 trace 的离线回算

4 个 rank × 3 个 micro，每组都有 16 个候选，共 19,079 次 GPU 启动。取每组每个候选的 kernel 耗时中位数，除以该组最快中位数，再对 12 组等权统计。未计入在线搜索耗时。[逐组数据](sweeps.csv)含重复次数和微秒值。

| 方案 | 平均额外耗时 | 中位 | 最坏 | 命中该组最快 |
|---|---:|---:|---:|---:|
| default，统一 BD=32，4 warps | 10.91% | 1.10% | 44.47% | 6/12 |
| full，按下面两类分别用 BD=32 或 16，均为 4 warps | 1.56% | 0% | 6.60% | 8/12 |

两类方案中的第二种平均多约 14 微秒/次，最大约 74 微秒。按 30 层估算，平均每个 micro 多约 0.42 毫秒。首遇新键时原先的长卷积反向约 13–33 秒，预选可省候选搜索，仍可能编译选中的 kernel。上表仅为采集样本回算，无法直接推出整步加速。完整训练的梯度一致性仍待验证。

按相同 BD=32、4 warps 观察，rank 0/8 使用 110 寄存器/线程、16 KiB 共享内存，三组都选 BD=32。rank 2/10 使用 186 寄存器/线程、64 KiB 共享内存，综合选 BD=16。分别只用一台机器的数据选参，均得到相同组合。

本地 FLA 的 CP 首段不传 initial_state，后续段传 BF16 initial_state，导致不同编译分支和 dtype 签名。由此推断两类对应关系，尚需在训练 worker 核实真实签名。配置按张量签名区分，不依赖固定 rank 编号。若未匹配，full 回退到 BD=32。不要把回算的 1.56% 当作已测的上线结果。

## 使用范围

在仓库根目录，按需将这两个变量传给 Ray Actor，在导入 FLA 前生效。

```bash
export FLA_CONFIG_DIR="$PWD/scripts/hope/runtime_cache/fla_configs/a100"
export FLA_CACHE_MODE=full
```

[同一份 JSON](../../../scripts/hope/runtime_cache/fla_configs/a100/causal_conv1d_bwd_kernel.json) 也支持将模式设成 default 做统一参数对照。full 的模糊匹配忽略数值字段，包括 D、W 和 NB。模板中的 NB=9 仅用于匹配。只建议此模型、精度和并行布局试用。其他 kernel 没有提供配置，会回到 Triton。恢复原环境并重启 worker 即可撤回。

上线对照应核对每类实际命中的 BD、首次调用和热调用耗时、梯度误差及 update_actor。注意 NB 仍是 constexpr，新 NB 仍可能触发 JIT。

## 持久化与并发

**安装仓库默认钩子后的复测。** [逐卡记录](persistent_cache.csv)来自 4 张 A100，分别使用 8192、8192、11264、13568 token。运行 bench_gpu.py --first disabled，未传 --cache-dir。关闭 FLA 预置查表后，第一轮空目录中两张 8192 卡均运行了调优。193 个编译组的文件引用均完整。第二轮重启全部进程，8/8 个反向调用复用缓存，目标 kernel 的调优时间均为零。无状态分支首次调用平均从 17.11 秒降至 0.697 秒，随后有状态分支从 40.42 秒降至 0.026 秒。后一项已完成进程初始化。只验证了同机访问共享盘，未验证跨节点并发或整步收益。

### 修改前的排查记录

本次排查前，.venv 通过 00_verl_shared_cache_defaults.pth 加载 _verl_shared_cache_defaults.py。默认每次 Python 启动都会重设 TRITON_CACHE_DIR 到带 PID 和随机后缀的目录。实测即使 shell 显式设置目录，两个进程仍各自重新调优。该隔离也覆盖 TorchInductor 等组件。不要为共享 Triton 全局关闭隔离。微基准的 --cache-dir 在 Python 启动后仅重设 Triton 路径，生产中也应在 Actor 内核初始化前确认实际路径。远端 worker 是否使用同一启动钩子需核实。

实测第三轮 reuse_auto_first 在四个新进程中分别复用第一轮对应卡的 Triton 目录，关闭 FLA 预选后 8/8 仍命中，调优耗时均为零。无状态首次调用平均 0.677 秒，随后有状态分支首次调用平均 0.0093 秒，后者已享受进程初始化。验证的是同机跨进程复用，未测试跨节点挂载。统一 default 的 dw 最大相对 L2 误差为 3.79e-5。

在独占测试卡上复核跨进程缓存，可在仓库根目录运行下列命令。用新的目录测冷启动，第二次沿用同一目录。

```bash
d=docs/reports/fla-a100-1204
cache=$(mktemp -d)
for run in cold warm; do
  .venv/bin/python "$d/bench_gpu.py" --tokens 11264 --first disabled --cache-dir "$cache"
done
```

当前 FLA 默认启用 Triton 调优结果落盘。TRITON_CACHE_DIR 的进程内有效值决定存放位置。Triton 查询未命中后直接跑 benchmark，没有同键互斥。文件使用独立临时目录再 os.replace。在支持原子替换的文件系统上，单文件发布避免读到半写内容，多个写者仍可覆盖彼此。正在运行的进程可能继续使用各自的内存结果。

在本工作区共享盘的独立临时目录，用实际 Triton 读写路径、模拟 GPU 目标和候选耗时，强制 8 个进程同时冷 miss。8 个都跑了 16 个候选，最后留下一个完整 JSON。第二轮 8 个新进程全部命中，未调用 benchmark。这个测试只覆盖单机多进程和单个调优 JSON，不保证跨机文件系统语义或整套编译产物的一致性。

现已在本 checkout 安装[持久化钩子](../../start/ling3_native_environment.md#5-共享缓存与多进程编译)。默认路径为仓库 .cache/triton，原生隔离和 os.replace 的描述仅适用于修改前或显式使用原生管理器的情况。FLA 小配置文件可以共享只读。

## 复核

将四份 nsys-rep 分别用 nsys export -t sqlite 导出，保留 actor_rank 开头的文件名。以下从仓库根目录执行，将导出路径换成本地路径。选参脚本的网格反推和编译资源特征仅适用于这次采集。

```bash
d=docs/reports/fla-a100-1204
.venv/bin/python "$d/select_config.py" --out /tmp/fla-replay /path/to/exports/actor_rank*.sqlite
.venv/bin/python -B "$d/check_cache.py"
```

[选参脚本](select_config.py)生成 CSV 和配置。[缓存测试](check_cache.py)在 CPU 上替代最终 GPU launch，检查安装版本的 FLA 参数分派和 Triton 持久化读写，不运行训练。
