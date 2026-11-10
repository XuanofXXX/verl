# TMax + ME2B + verl GRPO

训练入口：`scripts/hope/terminal_bench/qwen35_35a3b_grpo_tmax_me2b.sh`。
复用现有 Megatron / vLLM 模板并加载 Qwen3.5-35B-A3B，启用 V1 trainer，默认 batch=32、
rollout n=8、actor PP=1、prompt=8192、response=40960。后者是所有模型输出和工具
观察的累计 token 预算。2 个 agent worker，各最多 4 个活动沙箱。

当前实验固定使用 `data/tmax_me2b/subset100` 的 100 个合格任务，90 个用于训练、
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
export E2B_API_KEY_FILE="$PWD/output/tmax_me2b/api_key"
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
