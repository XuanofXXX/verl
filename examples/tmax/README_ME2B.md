# TMax + ME2B + verl GRPO

训练入口：`scripts/hope/terminal_bench/qwen35_35a3b_grpo_tmax_me2b.sh`。
复用现有 Megatron / vLLM 模板并加载 Qwen3.5-35B-A3B，启用 V1 trainer，默认 batch=32、
rollout n=8、actor PP=1、prompt=8192、response=40960。后者是所有模型输出和工具
观察的累计 token 预算。2 个 agent worker，各最多 4 个活动沙箱。

默认静态配置使用 `data/tmax_me2b/subset100` 的 100 个合格任务，90 个用于训练、
10 个用于内部验证。启动预检会核对 parquet、模板映射与 `subset.json` 完全一致。

`build_tasks` 构建的是 Terminal-Bench 2 的评测环境。TMax 使用自己的任务、初始
文件系统和 verifier；不能把 TMax prompt 放进 TB2 模板来训练。本例用 TMax 做
训练/内部验证，TB2 独立评测。模型经 `qwen3_coder` XML `bash` 工具调用操作 ME2B，结束后
运行 Harbor verifier，得分作为 GRPO reward，工具输出不参与模型 loss。

## Python 与凭据

以下命令从仓库根目录执行。模型训练保持 `.venv`；Harbor/ME2B 使用已经验证的
`.venv-harbor`（Harbor 0.24.0、mt-e2b 0.0.7），每条 rollout 启动独立 CPU 子进程，
无需把 Harbor 依赖装进训练 Python，也不要求训练节点有 Docker。

```bash
export PYTHONPATH="$PWD:$PWD/benchmark${PYTHONPATH:+:$PYTHONPATH}"
export E2B_API_KEY_FILE="$PWD/../../.secrets/e2b_api_key"
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1,.sankuai.com"
export no_proxy="${no_proxy:+$no_proxy,}localhost,127.0.0.1,.sankuai.com"
```

凭据文件只存 key 文本，权限应为 `600`，放在各 worker 可见的共享盘。
训练入口会清除环境中的 `E2B_API_KEY`，避免现有模板的 `env` 日志记录它；仅 Harbor
子进程读取凭据文件。`configure_me2b` 可用 `--api-key-file` 指定其他文件。
外网下载沿用环境中可用的代理；不要把 localhost 代理传给远程沙箱。

## 下载与准备

```bash
# 固定首次解析的 dataset.json；回执验证后续运行，失败可用同一命令续传。
PYTHONPATH=.:benchmark .venv-harbor/bin/python -m harbor_me2b.download_training --workers 32

# 复用现成的 ubuntu-22（mjd2pueguaa49t3d6drm），不重建基础模板。
# sandbox-env.json 为本次已验证可用的非敏感代理配置。
# 公共依赖模板不含题目文件；已有 manifest 时仅验收、直接复用。
PYTHONPATH=.:benchmark .venv-harbor/bin/python -m harbor_me2b.build_training_base

# 断点续跑使用同一命令；目录锁阻止重复提交同一批次。
PYTHONPATH=.:benchmark .venv-harbor/bin/python -m harbor_me2b.prepare_training \
  --count 100 --valid-size 10 --workers 3 --attempts 3 \
  --sandbox-env data/tmax_me2b/sandbox-env.json
PREFLIGHT_ONLY=1 bash scripts/hope/terminal_bench/qwen35_35a3b_grpo_tmax_me2b.sh
```

流水线优先选择环境清单中使用共享基础安装层的任务，再按任务名选择不同 prompt，
构建并运行原始 verifier；拒绝 pytest 收集/导入
错误和 no-op 已得满分的任务，失败项记录在 `preparation.json`，并补选下一题。
最多检查 400 个候选，取得 100 个合格任务后停止，自动生成固定清单、模板映射、
90/10 parquet 和训练配置。它是环境可用的初始子集，不代表 TMax 全集分布。
这批发布任务没有 oracle，流水线显式允许；no-op 验收不能证明任务可解。

通用依赖模板为 `ubuntu-22-devtools-0e71b3e0`，其来源记录在
`data/tmax_me2b/shared-base/manifest.json`。只复用完全相同的 Dockerfile 安装前缀和
脚本哈希；任务自己的 fixture 和初始化步骤继续执行，原始任务文件不修改。
该模板仍属于适配环境，不声称与原发布镜像完全等价。

模板按完整任务资产哈希复用构建缓存；训练 parquet 同时记录任务哈希和验收时的
模板 ID。文件或模板变化后必须重新验收/预处理。相同指令去重、训练/验证按固定 seed
划分；预检拒绝空数据、训练任务少于 batch、过期模板和错误解释器版本。

构建始终 `skip_cache=False`，COPY 不强制重传。网络超时/连接重置默认重试 3 次。
ME2B 缓存快照不会保留 `/tmp` 安装脚本：构建器将这类脚本 COPY 到持久暂存目录，
然后在执行脚本的同一个 RUN 中还原原始 `/tmp` 路径并清理，不改任务源文件。
新基础镜像才使用 `--build-base --base <通用名称>`，镜像来自
`docker.1ms.run/library/ubuntu:22.04`；不要给可复用基础模板加项目/任务前缀。

构建器目前只接受单阶段 `ubuntu:22.04` 任务，不支持 Compose、多阶段/GPU 等任务，
会在报告中明确失败。平台模板的系统、资源和进程语义与原始 Docker 镜像存在差异，
因此保留 `official_environment=false`，训练配置显式允许。TB2 评测默认仍拒绝替代
环境，不会把训练模板宣称为官方等价环境。构建成功不代表 verifier 验收通过。

如果 verifier 需要额外下载，使用非敏感 JSON 文件配置沙箱自己的 `http_proxy`、
`https_proxy`、`no_proxy`，用 `configure_me2b --sandbox-env FILE` 写入训练配置；
验收时也应使用 `qualify --sandbox-env FILE` 传入同一配置，保持环境一致。不要把模型
或训练节点的所有环境变量传入沙箱。

## V1 动态模板池

用 `--pool-capacity` 限制每个作业同时持有的临时题目模板数。默认 0 沿用固定模板。
准备数据时仍逐题构建并运行 verifier，合格后就可以释放模板，因此题库可以大于平台空余名额。
共享基础模板、已有固定模板和其他作业另占配额。支持的 Dockerfile 范围与上文相同。

### Qwen3.5 Agentic 的 4000 题配置

Qwen3.5 的 `DATA=agentic` 把 4000 道 TMax 题全部用于训练。V1 的 `data.val_files`
只读取 Terminal-Bench 2 测试集。已有合格题库时，在仓库根目录离线生成训练与测试文件即可。

```bash
.venv/bin/python -m examples.tmax.prepare_agentic
.venv/bin/python -m examples.tmax.configure_me2b --preflight data/tmax_me2b/pool4000/agentic/agent_loop.yaml --train-batch-size 16
bash scripts/hope/qwen35/agentic_grpo_a2r2_muon_64bs.sh --check
```

[离线准备程序](prepare_agentic.py)在题库的 `agentic/` 子目录生成 `train.parquet` 和
`test.parquet`。对于已有的 3600/400 分割，原训练题后追加原验证题，统一标为 train
并重编索引，保留历史文件。预检按任务哈希和去除首尾空白的指令检查重复。

测试使用 `benchmark/terminal-bench-2` 以及
`benchmark/harbor_me2b/runs/qwen35-full89-262k-infra-fixed/templates.json` 中已构建的固定模板。
可用 `--template-map` 指定另一份模板清单。当前 89 题中排除 3 道生物序列构建题和 4 道
攻击性安全任务，剩余 82 题按目录名排序。测试走独立的 `terminal_bench_2` agent，
不占用 TMax 模板池。它复用训练的 Bash 交互方式和时限，由各题原始 verifier 计分。
默认每 10 步测试一次，每题采样 2 次。指标标注为 `terminal_bench_2`，
仅用于比较同一子集和配置下的模型，不能作为官方全量成绩或直接对比历史 Terminus-2 评测。

只有需要重新构建 TMax 题库时才运行以下命令。中断后可重复执行。

```bash
bash scripts/hope/qwen35/prepare_tmax_pool4000.sh
```

[准备脚本](../../scripts/hope/qwen35/prepare_tmax_pool4000.sh)从本机向 ME2B 提交临时模板构建并逐题运行 verifier。
首次准备会为本批入选题目执行构建和验收，平台可复用已有构建层。池满时回收空闲模板，结束时清池。
进度在 `data/tmax_me2b/pool4000/preparation.json`。同目录已有 `candidates.json` 时，脚本沿用这份候选名单，
续跑时准备程序会校验其哈希。本次候选名单排除了 `subset100` 与 `pool500` 的验证提示。

| 参数 | 当前值 | 作用 |
| --- | --- | --- |
| `--count`、`--valid-size`、`--max-candidates` | 4000、0、8000 | 全部 4000 题入训。候选不足或达到检查上限会报错。 |
| `--pool-capacity`、`--workers` | 64、2 | 启用动态模板池，最多同时持有 64 个题目模板，最多 2 路构建。准备程序会把两项写入训练用的 agent 配置。 |
| `--max-concurrent` | 50 | 每个 agent worker 最多 50 条活动轨迹。[V1 训练配置](../../verl/trainer/config/ppo_tmax.yaml)默认有 2 个 worker，单作业最多 100 条。 |

[Qwen3.5 公共入口](../../scripts/hope/qwen35/run_qwen35.sh)的 `DATA=agentic` 默认读取 `data/tmax_me2b/pool4000`。
准备程序生成的 `trainer.yaml` 选择 `PooledTMaxDataset`，由 DataLoader 按取题顺序预构建。
使用其他已验收的题库时，设置 `TMAX_DATA_DIR` 并先执行
`.venv/bin/python -m examples.tmax.prepare_agentic --pool "$TMAX_DATA_DIR"`。

### 其他池容量示例

例如，沿用当前 A2R2 的 100 轮和每 worker 50 个沙箱上限，先准备一个较大子集。
16 个名额、2 个构建线程只是起始配置，运行前按实际空余配额调整。

```bash
export TMAX_DATA_DIR="$PWD/data/tmax_me2b/pool256"
PYTHONPATH=.:benchmark .venv-harbor/bin/python -m harbor_me2b.prepare_training \
  --output "$TMAX_DATA_DIR" --count 256 --valid-size 16 --max-candidates 1024 \
  --pool-capacity 16 --workers 2 --max-turns 100 --max-concurrent 50
PREFLIGHT_ONLY=1 bash scripts/hope/terminal_bench/tmax_a2r2.sh
```

训练仍使用 `tmax_a2r2.sh`。确保远端启动脚本也收到同一个绝对路径 `TMAX_DATA_DIR`。
若只想切换已有 100 题，使用下面的独立目录，保留原始数据和模板。

```bash
export TMAX_DATA_DIR="$PWD/data/tmax_me2b/pool100"
mkdir -p "$TMAX_DATA_DIR"
cp data/tmax_me2b/subset100/{train.parquet,valid.parquet,manifest.json,templates.json,subset.json,qualification.json} "$TMAX_DATA_DIR/"
.venv/bin/python -m examples.tmax.configure_me2b --data-dir "$TMAX_DATA_DIR" \
  --sandbox-env data/tmax_me2b/sandbox-env.json --max-turns 100 --max-concurrent 50 \
  --pool-capacity 16 --pool-workers 2 --pool-wait-timeout 1800
PREFLIGHT_ONLY=1 bash scripts/hope/terminal_bench/tmax_a2r2.sh
```

- V1 在 fit 期间启动一个协调进程。训练和验证共用它。各节点需要可读写同一个绝对路径
  `tmax.sandbox.log_dir`，并能连通 driver 的 Ray 节点 IP 和动态 TCP 端口。各作业使用独立目录。
- DataLoader 取题时异步预构建，沿用实际采样顺序。提前量取决于 worker 数和预取深度。
  设为零个 worker 时只能随取随建。未命中时 rollout 等待构建，默认最多 1800 秒。
  同题并发共享一次构建，每条轨迹独立创建沙箱。等待模板不计入答题时间。
- 池满时按最近使用顺序回收空闲模板。全部占用时等待。只有登记的临时模板且别名、构建 ID
  一致、平台上无关联沙箱时才删除。正常结束时清池。进程被强杀后，在同一日志目录重新启动
  会核对遗留的 `owned.json`，仍有沙箱或身份不符时停止并报错。平台已受理但尚未登记 ID
  时若断电，需按构建日志和随机别名人工核查。不会扫描删除其他作业的模板。
- `templates.json` 保留验收记录。重建沿用当时的底座和构建环境，允许平台复用上传文件和构建层。
  缓存可能过期，外部依赖也可能变化。实际模板和构建 ID 写入各 trial 的 `task.json`。
  查看 `.template-pool/pool.log` 中的构建、等待、回收时间和各模板的 `build.log`。

### 单槽位实测

在独立目录准备两道合格题，设置 `--count 2 --valid-size 1 --pool-capacity 1 --workers 1`。
下面的探针使用 Hydra、一个 StatefulDataLoader worker 和真实 Harbor 沙箱，输出目录须为新目录。

```bash
.venv/bin/python -m examples.tmax.probe_pool \
  --config "$TWO_TASK_DIR/agent_loop.yaml" --output "$NEW_PROBE_DIR"
```

探针按 A、B、A 取题，第一轮并发启动两个沙箱，检查模板复用和文件隔离。
两道题各执行一次 no-op verifier。每次都等预取完成再计沙箱启动时间，不能据此推算训练时能隐藏多少构建开销。
2026-12-06 在已有基础模板上，音频题和 CSV 题首次验收的构建分别耗时 35.3 秒和 107.6 秒。
两题的 task.toml 都未提供成品 docker_image。ME2B 接收构建配方，缓存命中时直接复用平台上的层，
日志无法判断是谁创建了这些层。回收后再次构建，三次分别命中 14/14、6/6、14/14 个 builder 步骤。

| 取题顺序 | ME2B 构建调用 | 取题到就绪（含换题回收） | 就绪后启动独立沙箱 |
| --- | ---: | ---: | ---: |
| 音频 A，两条并发 | 13.76 s | 13.91 s | 3.17 / 3.27 s |
| CSV B | 11.34 s | 12.68 s | 2.45 s |
| 再取 A | 14.80 s | 15.99 s | 3.14 s |

已就绪模板的租用等待为 0.096 至 0.111 秒，包含在沙箱启动时间内。
[复测明细](../../benchmark/harbor_me2b/runs/tmax-pool-smoke-20261206/live4/timings.json)
和[协调进程日志](../../benchmark/harbor_me2b/runs/tmax-pool-smoke-20261206/live4/trials/.template-pool/pool.log)
保存在共享盘，未纳入 Git。该测试不加载模型，也不测跨节点吞吐。

## 提交训练

数据和模板验收完成后：

```bash
cd scripts/hope
bash run.sh terminal_bench/qwen35_35a3b_grpo_tmax_me2b.sh
```

每个远程 worker 加载模型前执行预检，不自动下载或构建全量模板。训练超参仍用模板
环境变量覆盖，例如 `TOTAL_TRAINING_STEPS`。入口固定使用 `Qwen3.5-35B-A3B`，
清空 `DIST_CKPT_PATH` 以加载 HF 权重，`ppo_tmax_me2b` 选择 `qwen3_coder` XML
工具解析器；TMax 从 `rollout.multi_turn.format` 读取解析格式。
更换模型还需匹配已有 Megatron 支持、并行配置与工具调用格式。
生成的 Hydra 配置使用共享盘绝对路径，Ray 不必继承提交端的额外环境变量；生成的
runtime 配置排除 `.venv-harbor`、数据集和 benchmark 产物，避免打包大量共享资产。

此入口固定关闭 DAPO group filtering。默认单命令 180 秒、解题 1200 秒、评分独立
600 秒，可通过 `TMAX_COMMAND_TIMEOUT`、`TMAX_EPISODE_TIMEOUT`、
`TMAX_VERIFIER_TIMEOUT` 覆盖。评分使用显式 `verifier_timeout_override`，不再被
原任务 120 秒的上限截断；这是训练预算调整，不代表原始 benchmark 时限下的成绩。

混合 Agentic 作业里，`TMAX_VERIFIER_TIMEOUT` 仅控制 TMax。对
`data_source=terminal_bench_2`，判分直接使用每题 task.toml 的 verifier.timeout_sec，
不套用 sandbox 的 600 秒上限。命令与作答时间仍采用启动参数。
V1 在 `val-aux/terminal_bench_2/` 记录 `episode_timeout_rate`、`verifier_timeout_rate`
和 `valid_return_rate`。分母均为本次计划的采样条数，有效返回包含判分为零的样本。
作答超时后仍执行判分，因此三率可重叠。失败时没有奖励行，worker 会在
`trials/timeouts/<step>/<phase>/` 记录超时会话，汇总时仅统计本轮派发的 uid 和 session。
[双机只验证入口](../../scripts/hope/qwen35/agentic_eval.sh) 默认加载 Base，指定
`EVAL_CKPT` 为 global_step_N 目录可复测已保存的权重。

预检完成后直接使用数据目录中的固定 trainer、agent 和 runtime YAML，不再生成运行配置。
PPO、GRPO 实验脚本通过 `EXTRA` 数组向模板传递 Hydra 参数，集中指定数据路径、
agent 配置路径及 `tmax.sandbox` 下的超时和日志目录。主配置随 Ray 请求传递到
agent worker，不依赖 worker 环境变量。

训练主日志仍为 `output/<exp>/log_rank0.log`；template 显式传入 `tmax.sandbox.log_dir=${LOG_DIR}/trials`，
逐轨迹日志默认在 `${LOG_DIR}/trials/<uuid>/`。可在脚本中设置 `TMAX_LOG_DIR=/共享盘/本次实验/trials`，
或通过脚本参数 `tmax.sandbox.log_dir=/共享盘/本次实验/trials` 覆盖。
主配置中的运行参数优先于固定 agent YAML 中的默认值。`task.json` 保存实际预算，`trajectory.jsonl` 保存 prompt uid、
session、原始模型输出、工具反馈及结束原因；`commands.jsonl` 保存命令耗时、
退出码、截断及超时标志，`verifier_status.json` 保存评分阶段和异常类型。
V1 rollout 保留 trial 路径、结束原因和 verifier 分数。
命令输出由独立读取进程限量保存并继续消费，不再限制任务文件大小，也不会因
输出达到上限而触发 SIGPIPE。正常返回的 shell 所启动的后台服务可以继续运行。
达到解题预算后，保留最近一次完整 assistant 输出及其 logprob/routing 对齐，再对
当前环境评分；尚无完整模型输出或基础设施故障仍报错，不制造负奖励。
评分异常/超时时先用独立 30 秒预算回收日志，再销毁实例。
沙箱创建/执行/verifier 异常使该请求失败，不把基础设施错误伪装成 reward 0；正常完成、
异常和取消都触发清理。进程强杀仍可能遗留实例，平台 TTL 是最后的回收保障。

## CPU 检查

```bash
.venv/bin/python -m pytest -q \
  tests/experimental/agent_loop/test_tmax_on_cpu.py \
  tests/experimental/agent_loop/test_tmax_remote_on_cpu.py \
  tests/experimental/agent_loop/test_tmax_sandbox_on_cpu.py \
  tests/trainer/ppo/v1/test_rollout_diagnostics_on_cpu.py
PYTHONPATH=.:benchmark .venv-harbor/bin/python -m pytest -q \
  benchmark/harbor_me2b/test_training.py \
  benchmark/harbor_me2b/test_environment.py \
  benchmark/harbor_me2b/test_build_source.py
```

CPU 测试覆盖真实子进程协议、取消清理、模板/资产校验、远程 reward 清理、多轮 loss
mask 和 V1 TransferQueue 的实际发布方法；GPU 训练结果须以真实运行日志为准。
