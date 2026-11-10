# TMax terminal tasks + GRPO

ME2B 沙箱训练入口及数据准备见 [README_ME2B.md](README_ME2B.md)。下文描述原有 Docker 后端。

本例将 [TMax-15K 的 Harbor 任务](https://github.com/hamishivi/tmax) 接入现有
Qwen3-30B-A3B / Megatron / vLLM 训练链路。使用本地 Harbor 格式任务目录，
不直接读取 open-instruct 的训练 parquet，也不使用其 DPPO 优化器。

## 训练和环境语义

- `TMaxAgentLoop` 使用 Qwen/Hermes `bash` 工具调用。每条轨迹拥有一个全新 Docker
  环境；文件和服务跨调用保留，shell 的 `cd` / 环境变量不跨调用保留。
- 模型 token 的 loss mask 为 1，工具输出为 0。最终动作即使碰到轮次或 token
  上限也会执行，再验证最终环境状态。无工具调用的回答表示结束。
- 只使用官方 Harbor verifier 的 `reward`，接受有限的 `[0,1]` 分数，不用模型
  自报成功、shell exit code 或最终回答文本判分。缺失/非法 reward、容器启动失败、
  执行服务异常、verifier 超时会终止当前训练请求，不伪装成任务得分 0。
- 命令默认限时 60 秒，stdout/stderr 各保留 8192 字符，临时输出文件有大小限制。
  CPU/内存遵循任务配置；未配置时为 2 CPU / 4 GiB，不分配 GPU。
  整条轨迹遵循任务的 agent timeout，未配置时为 1800 秒；超过时中止并清理。
- 默认 2 个 agent worker，每个最多 4 个活动沙盒；batch=32、n=8 的 256 条轨迹
  分批执行，不会同时启动 256 个容器。正常结束、失败和取消时均尝试删除环境；
  进程被强杀时仍需容器运行平台清理孤儿资源。
- 保留参考实验的 rollout routing capture，并验证最终 capture 覆盖累计轨迹。
  `ROUTING_REPLAY_MODE=disabled`；路由漂移统计保持开启。

沙盒实现固定参考 Harbor commit
`d5ac1be17f575852eaf4fffc4072fd18481c209b`（0.24.0 开发版）。升级后须重跑 smoke，
不要直接换成不固定版本的 `harbor`。

## 准备与验收

以下命令在仓库根目录执行。必须在**有可用 Docker daemon / Compose 的 CPU 节点**
完成环境验收；本地的 Python 环境与 Hope 训练容器不是同一个环境。Harbor 依赖也要
安装到实际运行 agent worker 的远程 Python 环境；复用既有 uv 环境和已配置的包索引。

```bash
.venv/bin/python -m examples.tmax.probe_sandbox --output output/tmax_sandbox_probe.json
uv pip install --python .venv/bin/python -r examples/tmax/requirements.txt
docker info
docker compose version

# 先验证本例的小任务：应输出 no_op=0、oracle=1。
.venv/bin/python -m examples.tmax.qualify \
  --tasks-root examples/tmax/smoke_task \
  --report /tmp/tmax-smoke.json --log-dir output/tmax_smoke

# 下载官方 Harbor 版本；下载后记录实际版本号，后续不要使用漂移的 latest。
.venv/bin/harbor download 'tmax/TMax-15K-Harbor@latest'
# 将下面路径改为下载命令返回的任务目录；放在各 worker 可见的共享盘。
TMAX_TASKS=/absolute/shared/path/to/TMax-15K-Harbor
.venv/bin/python -m examples.tmax.qualify \
  --tasks-root "$TMAX_TASKS" --limit 10 \
  --report data/tmax/qualification-smoke.json

# 小规模通过后再验收整个训练任务集，仍然不需要 GPU。
.venv/bin/python -m examples.tmax.qualify \
  --tasks-root "$TMAX_TASKS" --report data/tmax/qualification.json
.venv/bin/python -m examples.tmax.prepare_data \
  --tasks-root "$TMAX_TASKS" --qualification-report data/tmax/qualification.json \
  --output-dir data/tmax --valid-size 128 --seed 42
```

默认只纳入空操作得分 0、参考解得分 1 的任务。若发布任务没有 `solution/solve.sh`，
报告中的 `oracle` 为 null；可用 `--allow-no-oracle` 纳入通过空操作检查的任务，
但这仅证明空操作不能通过，**不证明任务可解**。参考解失败和基础设施报错的任务
始终排除。预处理按任务哈希确定划分、对相同指令去重，输出 manifest；运行时重新
校验任务全部资产哈希，资产变化后必须重新验收和预处理。验证集是 TMax 内部留出集，
不等同于 Terminal-Bench 泛化成绩；外部 benchmark 请独立评估。

当前支持 Linux、单阶段、共享环境 verifier 的 Harbor 任务，包括 Docker Compose
环境。多阶段、独立 verifier 环境、`verifier.collect` 和阶段级网络策略会明确拒绝；
环境级网络策略由 Harbor 执行。任务定义、Dockerfile
和 compose 配置应来自已审查的数据源。不要把训练节点凭据、共享盘或 Docker socket
挂入任务容器。可配置外部网络的任务需在运行平台限制集群内网访问。

测试和参考解不会由本 adapter 挂载给 rollout；verifier 在 rollout 结束后才上传 tests，
并丢弃已有 reward 文件。但共享容器中的 root agent 仍能修改运行时或遗留后台进程；
这不是完全防 reward hacking 的验证边界。需要强防篡改时，应另做只读 verifier +
隔离判题环境及成果导出协议；不能把本例的 no-op/oracle 检查当成该保障。

## 启动 Hope 实验

调整 `agent_loop.yaml` 中共享日志路径、并发、轮次和超时。任务路径、Harbor 依赖、
Docker daemon 必须在每个可能承载 agent worker 的节点上可用。
当前仅实现 Docker；没有 Docker 的 Hope 容器需要独立沙盒服务后端，不能把模型命令
回退到训练宿主机执行。

入口在每个 worker 加载模型前运行预检，结果写入共享盘
`output/tmax_preflight/<AFO_APPID>_<hostname>.json`。预检仅检查依赖和 Docker 可达性，
不拉镜像、不启动容器、不证明具体任务可运行；完整验收仍需上面的 qualification。

2026-10-09 本地实测：未发现 Docker/Podman/Apptainer 或常见 Docker socket；
user/PID/network namespace 可创建，但 mount namespace 报 `Operation not permitted`，
且无 `/dev/fuse`。当前节点不能完成本地容器验收。Hope 模板仅配置
`SYS_NICE,SYS_RESOURCE`，未声明 Docker socket 挂载；远程能力须以远程预检为准，
不能从当前节点推断。不要为这个探测直接提交完整 GPU 训练。

```bash
cd scripts/hope
bash run.sh routing_regret/qwen3_30a3b_grpo_tmax.sh
```

脚本沿用 `qwen3_30a3b_grpo_codecontests.sh` 的模板和超参：

| 参数 | 默认值 |
| --- | --- |
| advantage / policy loss | GRPO / vanilla |
| train batch / PPO mini batch | 32 / 32 |
| rollout n | 8 |
| prompt / response budget | 8192 / 16384 |
| actor PP / TP / EP / CP | 2 / 1 / 8 / 1 |
| actor LR / warmup ratio | 1e-6 / 0.1 |
| PPO clip low / high | 0.2 / 0.28 |
| KL loss coefficient | 0.1 |

16384 是**所有 assistant 输出 + terminal observations 的累计预算**，不是每轮配额。
TMax 长任务可能需要更长上下文，应先查看预算耗尽比例后再调；默认不擅自改参考超参。
模型和并行配置继续由已有模板管理，本例不修改模板或提交器。

训练主日志仍为原有 `log_rank0.log`；每条轨迹在 `output/tmax_trials/<uuid>/` 保存任务
哈希、命令记录和 verifier 输出，rollout extra fields 包含路径与结束原因。

## 测试与当前限制

```bash
.venv/bin/python -m pytest -q tests/experimental/agent_loop/test_tmax_on_cpu.py
TMAX_DOCKER_TEST=1 .venv/bin/python -m pytest -q \
  tests/experimental/agent_loop/test_tmax_on_cpu.py -k real_docker
```

CPU 单测使用假沙盒验证轨迹和数据协议，不能替代 Docker smoke。本次开发环境未提供
Docker/Apptainer，尚未完成真实 TMax 数据集、容器及 GPU 训练端到端验收；没有提交 Hope 任务。
