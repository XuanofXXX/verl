# Harbor 接入公司 sandbox

`Me2BEnvironment` 是 Harbor **0.24.0** 的自定义环境后端，使用
`mt-e2b==0.0.7`，通过 `--env harbor_me2b:Me2BEnvironment` 加载。
不修改 Harbor 源码，也不使用 notebook 中的 `pssdk`。

当前已按最新要求继续全量模板准备，保留平台构建缓存；统一操作指南见 [GUIDE.md](GUIDE.md)。此前十题评测记录保留供复现。当前基础模板为
`ubuntu_24`（`d1m1ygwovdpsqmhabbj4`），不是此前包含 CUDA 的 `ubuntu2404`。
十题配置见 `runs/ubuntu_24/pilot10-job-r2.json`，模板映射见
`runs/ubuntu_24/pilot-templates.json`；任务源文件和 verifier 均保持原样。

## 安装与鉴权

在仓库根目录执行。本工作区已安装独立的 `.venv-harbor`；原 `.venv` 不变。
仅在新 checkout 尚无该环境时创建：

```bash
uv venv --python .venv/bin/python .venv-harbor
```

公司默认镜像目前只有旧的同名 `harbor==0.1`（文档生成工具）。Harbor 评测框架
需要从官方 PyPI 安装；公司 SDK 使用 `sandbox.md` 指定的源：

```bash
uv pip install --python .venv-harbor/bin/python --index-url https://pypi.org/simple 'harbor==0.24.0'
uv pip install --python .venv-harbor/bin/python \
  --index-url http://pypi.sankuai.com/simple --allow-insecure-host pypi.sankuai.com \
  'mt-e2b==0.0.7'
export PYTHONPATH="$PWD/benchmark${PYTHONPATH:+:$PYTHONPATH}"
```

通过已有凭据管理方式设置 `E2B_API_KEY`，后端不内置或记录密钥。
SDK 根据 `/data/webapps/appenv` 选择公司域名，可用 `E2B_DOMAIN` 显式覆盖。
需要代理时保留 localhost、回环和集群内部地址的绕过规则，并将 `.sankuai.com`
加入当前进程的 `NO_PROXY` / `no_proxy`，避免公司 SDK 请求绕行外网代理。

## 宿主机 mini-swe-agent

新增 `harbor_me2b.mini_swe_agent:HostMiniSweAgent`，固定使用 `mini-swe-agent==2.4.6`。
mini 原生 `DefaultAgent` 循环和模型客户端运行在宿主机子进程，命令通过 IPC 交给
Harbor，再调用 `Me2BEnvironment.exec`。沙箱无需连接 vLLM，也无需安装 mini 或 tmux。
每条命令都是独立 shell，工作目录和用户沿用 Harbor 任务设置；跨命令的 `cd`、`export` 不保留。
任务模板名、原题文件和 verifier 不变。

```bash
uv pip install --python .venv-harbor/bin/python 'mini-swe-agent==2.4.6'
export PYTHONPATH="$PWD/benchmark${PYTHONPATH:+:$PYTHONPATH}"
export OPENAI_API_KEY=local-vllm
export LITELLM_LOCAL_MODEL_COST_MAP=True
```

默认 `mode=text` 使用官方 `mini_textbased.yaml`，解析 `mswea_bash_command` 代码块，
不要求 vLLM 配置 tool-call parser。`mode=tool` 使用官方工具调用配置，要求服务支持自动工具调用。
2026-10-26 实测当前 `127.0.0.1:18080` 的模型名为 `qwen35-35b-a3b`，上下文上限 **32768**，
自动工具调用未开启，因此已生成的配置选用 text 模式。mini 保持原生历史管理，
**没有 Terminus 的自动摘要**；上下文超限会记为模型调用失败，不会静默截断。

已准备 89 题配置 `runs/qwen35-mini-host/job.json`。从仓库根目录运行：

```bash
.venv-harbor/bin/harbor run --config benchmark/harbor_me2b/runs/qwen35-mini-host/job.json
```

该配置继承原配置的沙箱代理及网络预检。继承的 `10.229.18.27:8412` 曾出现不可达，
正式评测应以当次网络预检日志为准，不可达时需换成沙箱可达代理。宿主机访问 vLLM 与沙箱下载任务依赖
是两条独立链路。可用下面入口生成独立子集配置，同时替换代理；省略 `--task` 则保留全部任务：

```bash
PYTHONPATH=benchmark .venv-harbor/bin/python -m harbor_me2b.prepare_mini \
  --source-config benchmark/harbor_me2b/runs/qwen35-full89-262k-infra-fixed/job.json \
  --output benchmark/harbor_me2b/runs/mini-pilot/job.json \
  --job-name mini-pilot --task configure-git-webserver \
  --api-base http://127.0.0.1:18080/v1 \
  --model openai/qwen35-35b-a3b \
  --sandbox-proxy "$SANDBOX_HTTPS_PROXY"
```

2026-10-26 首次全量启动排障：宿主机 worker 未绕过 HTTP 代理，导致本地模型请求被发往
Squid；`environment.env.NO_PROXY` 只影响沙箱，不能修复宿主机请求。适配器现合并宿主机
`NO_PROXY`/`no_proxy` 并补充 `localhost,127.0.0.1,::1`，保留其他代理及绕过规则。
另将网络预检改为 HEAD，避免下载约 47 MB 的 PyPI 全索引导致误报超时。
原记录保留于 `runs/qwen35-mini-host/`，修复后重跑配置为
`runs/qwen35-mini-host-fixed/job.json`，尚未自动启动。

同次运行中，两个预检失败任务和一个初始化取消任务还反复出现
`Sandbox has not been started`：旧适配器在 `start()` 出错时提前销毁实例，随后 Harbor
回收日志/产物又访问该实例。现在由 Harbor 在回收结束后的 `finally` 中统一 `stop()`；
直接使用 `Me2BEnvironment` 的调用者也必须在 `finally` 调用 `stop()`，包括 `start()` 失败时。

默认最多 200 步、单命令 120 秒、单模型请求 180 秒、输出 4096 tokens，均可在 agent kwargs 中调整。
trial 总超时仍由 Harbor/task 配置控制。单命令超时返回给 mini；平台传输错误向 Harbor 抛出。
trial 取消时取消远程执行并杀死、回收宿主机 worker。原生轨迹逐消息原子保存到
`agent/mini-swe-agent.trajectory.json`，另存 Harbor `trajectory.json`、token 统计和 `mini-worker.log`。
text 模式在 ATIF 中保留文本命令；精确 action 字段以原生轨迹为准。

真实联调已通过，报告和轨迹见 `runs/qwen35-mini-host/smoke/`：现有 vLLM 生成命令，
独立 `ubuntu_24` 实例写入并读取文件，最后提交且销毁实例。它不是 TB 分数。
不下载依赖的诊断入口（先设置 `E2B_API_KEY`，输出目录必须尚不存在）：

```bash
PYTHONPATH=benchmark .venv-harbor/bin/python -m harbor_me2b.mini_smoke \
  --output benchmark/harbor_me2b/runs/mini-smoke-new
```

## 最小端到端诊断

创建 `regex-log` 的单独副本，保留参考解和测试函数，将 verifier 改为直接用
模板里的 Python 调用测试函数，避免下载 pytest、uv 和 Python。不会改原任务。
这会改变运行环境和验证入口，**结果不属于正式 Terminal-Bench 分数**。

```bash
.venv-harbor/bin/python -m harbor_me2b.make_smoke_task /tmp/me2b-smoke-task
.venv-harbor/bin/harbor run \
  --path /tmp/me2b-smoke-task --agent oracle \
  --env harbor_me2b:Me2BEnvironment \
  --ek template=base --ek sandbox_timeout=600 \
  --jobs-dir /tmp/me2b-jobs --job-name smoke --max-retries 0
```

生成器拒绝覆盖已有目录；重复运行需选择新目录或复用已经生成的任务。
2026-10-15 实测：Harbor 完整运行成功，1 trial、0 exceptions、reward 1.0；
日志和 reward 下载成功，实例已销毁。

## 运行真实任务

先在公司平台准备与任务环境一致的模板，再显式传入模板名称或 ID：

```bash
.venv-harbor/bin/harbor run \
  --path benchmark/terminal-bench-2/regex-log --agent oracle \
  --env harbor_me2b:Me2BEnvironment \
  --ek template=YOUR_TASK_TEMPLATE --ek sandbox_timeout=7200 \
  --jobs-dir /tmp/me2b-jobs --job-name regex-log --max-retries 0
```

模板必须包含任务镜像里的文件、依赖和启动服务。CPU、内存、磁盘来自模板；
当前后端不通过 `Sandbox.create()` 设置这些资源，运行时会明确提示。
默认按 root 执行；任务有非 root 默认用户时设置 `--ek template_user=USERNAME`。
Harbor 显式指定的 agent/verifier 用户优先。

任务声明的 `environment.workdir` 优先于 Dockerfile 最后一个 `WORKDIR`。
没有这两项时使用模板默认目录。每次 exec 都传递 cwd 和 env，shell 的 `cd`
和 `export` 不会跨调用持久化。`sandbox_timeout` 是单次租期，最多 3600 秒；
平台拒绝超过一小时的创建请求。适配器将较大值封顶，并每隔租期的三分之一
调用 SDK 续期；结束时取消续期并销毁实例。任务超时仍由 Harbor 控制。

默认 Debian `base` 模板仅适合接入诊断，不能替代所有任务镜像。此前原始
`regex-log/tests/test.sh` 实测遇到 APT HTTP 源 403 和 GitHub uv 下载超时；
正式运行前需要解决模板内的依赖下载链路。评分以 verifier 的 reward 为准，
不能用 shell 返回 0 代替评分成功。

本次经 Harbor 运行未修改的原任务（仍选 `base`，验证时间缩短到 180 秒）时，
oracle 已执行，验证阶段报 `VerifierTimeoutError`，随后实例正常销毁；没有得到
正式 reward。此次超时未回收 verifier 输出，不能仅凭该次结果确定具体卡住的
下载地址。完整诊断结果与原任务失败结果必须分开看待。

## 支持范围

SDK 使用稳定版 0.0.7：实测开发版 0.0.7.dev2 创建实例正常，但模板构建被
服务端拒绝，错误为 `invalid current version format: v0.0.7.dev2`。

- 异步命令执行；stdout、stderr 和非零退出码按 Harbor 的 `ExecResult` 返回。
- 命令超时或取消时终止已获取句柄的进程，不自动重放可能有副作用的命令。
- 文件及 tar 目录传输，保留可执行位、空目录和目录内相对符号链接；下载采用
  Harbor 的安全 tar 过滤器，不接受逃逸目标目录的链接。
- task、trial、exec、scoped 环境变量遵循 Harbor 的覆盖顺序。
- 每个 trial 创建独立实例；stop 总是销毁实例（包括 `delete=False`）。销毁失败
  保留句柄并抛错，不伪装成已清理。
- 支持创建时的 public/no-network 策略；不支持 allowlist 或运行中切换策略。
- 不支持自动模板构建、`--force-build`、Compose、GPU/TPU、Windows 容器、
  SSH stream 模式或强制 CPU/内存配额。需要这些能力时明确报错。

接入完整任务集的下一步是建立任务到模板的映射。建议将原任务镜像同步到公司
Pier 后构建模板，保留原始环境语义；当前公司 SDK 的 Dockerfile 解析器不支持
多阶段构建，不能直接批量转换所有任务。

## 测试

```bash
uv pip install --python .venv-harbor/bin/python pytest pytest-asyncio
PYTHONPATH=benchmark .venv-harbor/bin/python -m pytest benchmark/harbor_me2b -q
# 显式启用真实沙箱测试；另需已设置 E2B_API_KEY。
ME2B_LIVE_TEST=1 PYTHONPATH=benchmark \
  .venv-harbor/bin/python -m pytest benchmark/harbor_me2b/test_live.py -q
```

本地测试覆盖非零退出码、用户与环境变量优先级、超时终止、不重放命令、清理
失败后的重试以及不支持功能的拒绝。真实沙箱测试覆盖二进制、空目录、可执行位、
相对符号链接的往返，并确认超时命令不能继续创建文件。

## 本地 Qwen3.5 与全量任务准备

```bash
CUDA_VISIBLE_DEVICES=2,3 bash benchmark/harbor_me2b/serve_qwen35.sh
PYTHONPATH=benchmark .venv-harbor/bin/python -m harbor_me2b.prepare_tb2 \
  --output benchmark/harbor_me2b/runs/qwen35-tb2
```

启动脚本使用本地 Qwen3.5-35B-A3B 权重、TP=2、32K 上下文，监听
`127.0.0.1:18080`。GPU 编号必须根据实际空闲情况显式设置。生成器扫描全部
89 个任务，生成 `templates.json` 和 `job.json`；模板未填好前不要提交全量作业。
`template_map` 根据任务名称选择模板，并检查原任务的 docker_image 是否一致。
模型由运行 Harbor 的本机调用，沙箱不需要访问模型端口。

## 不拉任务镜像的源码构建

平台拉取 Docker Hub 实测连接超时。可从公司已有模板执行原任务 Dockerfile
中的 RUN/COPY/ENV/WORKDIR 等步骤。`build_source` 不会执行 FROM 拉镜像；
因此必须显式接受基础环境替换，并在 manifest 中记录环境差异。

```bash
PYTHONPATH=benchmark .venv-harbor/bin/python -m harbor_me2b.build_source \
  benchmark/terminal-bench-2/regex-log \
  --base base --alias tb2-regex-source-debian12 \
  --manifest benchmark/harbor_me2b/runs/qwen35-tb2/templates.json \
  --allow-base-substitution
```

公司 base 是 Debian 12/Python 3.11，不能自动等价替代 Ubuntu 24.04 或
Python 3.13。此构建方式产生的是适配环境，不是标准 TB2 环境。默认 base 构建时
将不可用的清华 APT 源替换为 Debian 官方 HTTPS 源，并安装 tmux。
regex-log 的源码模板已实测构建成功，不依赖 Docker Hub。

当前转换器可解析 86/89 个任务；`financial-document-processor` 多阶段构建、
`reshard-c4-data` 跨镜像 COPY 需要单独处理；`install-windows-3.11` 的 CMD
要求额外传入 `--ready-cmd`。可解析不等于构建成功，任务下载依赖仍可能失败。
Python 版本、系统依赖和资源配置需要逐任务对齐后才能报告正式评测结果。

本次全量运行要求保持原始环境一致。`template_map` 会拒绝
`official_environment=false` 的替代模板；诊断模板不写入正式任务的可运行映射。
所需的 7 类原始基础镜像及对应任务见生成的 `required_bases.json`。内部基础
镜像/模板未就绪前，全量 89 题尚未启动。

本地 Qwen3.5 已实测通过 Terminus-2 操作源码构建的诊断环境：1 trial、0
基础设施异常、reward 0（模型答案未通过原测试函数）。这不是标准 TB2 分数。
模型服务在接入验证后已停止，可用 `serve_qwen35.sh` 重新启动。

## 2026-10-16 模板构建验证

当前平台的 `from_template` 实测需使用别名：同一父模板
`krle6iddn7x4kywx9ky8` 用 ID 派生报 `not found in cluster`，用别名
`tb2-regex-source-debian12` 派生成功。SDK 文档虽声明支持 ID，此平台表现不同。
`Sandbox.create` 启动模板与构建父模板的解析不能混为一谈。
`probe_template_build.py` 可复现最小派生测试，仅从环境读取 `E2B_API_KEY`。

用户提供的 `mjd2pueguaa49t3d6drm` 启动后是 Ubuntu 22.04.5。
随后在团队模板列表发现 `ubuntu2404`（`x7fszd5x2yb8hsjgfaw4`），
实测为 Ubuntu 24.04.1。以下三个候选均从该别名执行原任务的构建指令成功：

| 任务 | 模板别名 | 模板 ID |
| --- | --- | --- |
| regex-log | tb2-ubuntu2404-regex-log | porne38m80c5ilqg2i8u |
| dna-insert | tb2-ubuntu2404-dna-insert | zout9k2766tpyxiwuoo0 |
| configure-git-webserver | tb2-ubuntu2404-configure-git-webserver | 7fwlxbqa9mw71qa3owwc |

构建日志、运行探测和文件校验结果见 `runs/ubuntu-template/`。
SDK 原生命令默认工作目录仍为 `/root`；Harbor 适配器需显式传入 `/app`。
Ubuntu 官方 apt 源在此次构建中可访问，无需更换源。
用户随后确认该模板源自 `ubuntu:24.04`。但进一步运行检查发现基础模板
还包含 CUDA 12.8、TensorRT 10.9、GCC、git 等额外组件，根盘已占用约
9532 MiB；包完整性检查也发现缺失文件（不仅是文档）。证据见
`runs/ubuntu-template/base-runtime-packages.txt` 和 `base-package-verification.txt`。
所以“源自原始镜像”尚不能证明当前模板与原始镜像环境一致。
候选保持 `official_environment=false`，不加入正式全量评测映射。
平台还会注入 envd、默认用户并改变部分目录权限。

后续 Ubuntu 批量试构建已停止提交，结果与远程构建状态保存在
`runs/ubuntu-batch/`。`halt.json` 记录停止原因；批量脚本检测到它时拒绝重启，
需要先解决基础环境差异。已发出的远程构建可能继续完成，停止本地提交
不等于取消平台构建。CPU/内存按任务设置，但成功模板的 `diskSizeMB=21204`，
与多数任务的 10240 MiB 配置不同，磁盘限制也需要进一步对齐。

## ubuntu_24 与原始 verifier 验证

新模板 `ubuntu_24` 实测 Ubuntu 24.04.2，根盘占用约 353 MiB，无此前的
CUDA、GCC、git、Python 预装项，`dpkg --audit` 无输出。派生任务按指定
CPU/内存启动成功；1 CPU/2048 MiB 的任务实测可见 1 CPU、约 1994 MiB
内存、约 10 GiB 可用磁盘。保留平台注入工具/用户/内核等差异说明，
不声称源构建与原始预构建镜像具有相同 digest。

原始 `regex-log` oracle 首次运行时 GitHub uv 下载超时，脚本最终写出
reward 0，但测试并未执行，不能归为模型/参考解失败。通过 Harbor 的
`environment.env` 配置现有公司 HTTPS 代理后，原始任务与原始 verifier
48 秒跑通：1 trial、0 exceptions、reward 1，pytest 实际通过 1 项测试。
详见 `runs/ubuntu_24/jobs/regex-original-oracle-proxy/`。

首批 Qwen 十题启动曾因 7200 秒 TTL 被平台整体拒绝，10 项均为环境创建
异常，没有模型推理；失败记录保留在 `qwen35-tb2-pilot10`。修复已通过
真实创建/续期/命令检查及 14 项本地测试，重跑使用 `qwen35-tb2-pilot10-r2`。
配置为本地 Qwen3.5-35B-A3B、BF16、TP=2、32K 上下文、4 题并发、
每题 1 次尝试、原始任务时限。该子集用于接入试跑，不代表全量 TB2 分数。

该十题试跑已完成，耗时 2938.4 秒（约 49 分钟）：3/10 通过，5 项
`AgentTimeoutError`，没有其他类型的 trial 异常。全部十题均执行了原始
pytest verifier；不是依赖安装失败产生的假零分。通过的任务是
`configure-git-webserver`、`constraints-scheduling`、`git-leak-recovery`。
逐题结果见 `runs/ubuntu_24/pilot10-results.csv`，完整汇总见
`runs/ubuntu_24/pilot10-final.json`。十个评测实例均已销毁，本轮模型服务已停止。

复现时先用 `serve_qwen35.sh` 启动模型，设置已有 `E2B_API_KEY`，再执行
以下命令（用新的 job name，避免覆盖结果）：

```bash
PYTHONPATH=benchmark OPENAI_API_KEY=local-vllm LITELLM_LOCAL_MODEL_COST_MAP=True \
  .venv-harbor/bin/harbor run \
  --config benchmark/harbor_me2b/runs/ubuntu_24/pilot10-job-r2.json \
  --job-name YOUR_NEW_JOB_NAME
```

公司 SDK 请求需保留前文的 `.sankuai.com` 代理绕过设置。该配置中的
HTTPS 代理用于沙箱内依赖下载；本地模型地址仍为 `127.0.0.1:18080/v1`。

另修复了 SDK COPY 与 Docker 的差异：目标目录不存在时 SDK 只执行移动，
不会自动创建目录。转换器现在显式创建 COPY 目标父目录。

## 平台诊断与失败日志保全（2026-10-26）

适配器在销毁沙箱前，分别限时回收 `/logs/verifier` 和 `/logs/agent` 到
`<trial>/infrastructure/recovered/`。这些是诊断快照，不覆盖 Harbor 的正式
reward、测试输出或本地 trajectory；历史上已销毁沙箱的缺失日志无法补回。
中断命令的已收到 stdout/stderr 保存为 `infrastructure/interrupted-*.txt`。
回收失败记录到 trial.log，不替换原始评测异常，也不阻止销毁沙箱。
动态日志仅在 tar 返回 1 且全部告警为 `file changed as we read it` 时保留
部分归档；权限、磁盘及其他打包错误仍然报错。

可通过 job 的 `environment.kwargs` 开启准备检查：

- `ensure_tmux: true`：在 agent 执行前检查、必要时安装 tmux，保存安装输出到
  `infrastructure/tmux-setup.txt`；安装失败直接报环境准备失败。
  `prepare_tb2` 生成的 Terminus-2 配置默认开启；通用环境适配器默认关闭。
- `network_probe_urls: ["https://pypi.org/simple/", "https://github.com/"]`：
  从实际沙箱用 curl 验证指定 HTTPS 地址，记录 HTTP 和代理 CONNECT 状态到
  `network-*.txt`，失败不进入解题。必要时准备 curl；无网络任务跳过网络探测。
  地址应按任务实际需求选择；通用站点通过不代表所有下载地址可用。
  不输出代理环境变量、不改变代理或 NO_PROXY、不修改 verifier。
- `disk_tmpdir: true`：为未显式指定 TMPDIR 的命令使用磁盘上的
  `/var/tmp/harbor-tmp`，避免平台小容量 `/tmp` tmpfs。保留原任务磁盘配额，
  不预装任务解题依赖。`resources.txt` 保存根目录与 /tmp 的容量及 inode 信息。

只有精确匹配的 `tmux has-session -t <安全会话名>` 健康检查会在传输异常后
有限重试（最多三次，默认整体 30 秒）；普通命令、安装及测试均不自动重放。
修复后的独立配置位于 `runs/qwen35-full89-262k-infra-fixed/job.json`，
对应历史结果索引为 `previous-run-audit.json`。该配置尚未启动，不代表代理已修复
或新一轮评测已通过；启动前仍需可用的 E2B_API_KEY 和本地模型服务。

### 在模板构建期预装 tmux

`build_ubuntu_batch` / `build_tasks` 现在在原任务构建层之后追加 tmux 安装与
`tmux -V` 验证，保留缓存、原始 Dockerfile、工作目录、最终 USER 和 CMD。
构建记录的 `harness_tmux_sha256` 参与复用检查，因此旧记录不会跳过新增工具层。
实例验收还会以最终用户运行 `tmux -V`。直接使用 `build_source` 时传入
`--preinstall-tmux` 开启同一层；通用源码转换函数默认关闭，避免影响训练模板。
运行期 `ensure_tmux` 保留为检查与旧模板兜底，新模板已有工具时不再执行 apt。
重新构建仍需要通过环境变量提供 E2B_API_KEY；已有评测映射不会自动改写。

2026-10-26 已重建并实测 `install-windows-3.11`：模板 ID
`id6ssrb1ev6npbgllhty`，沿用原别名 `tb2-u24-install-windows-3-11`。
此前验证用临时别名不作为正式入口；已通过原别名创建实例并再次验收。
原任务层命中缓存；构建沙箱 DNS 失败且旧代理不可达，因此通过宿主机代理下载
Ubuntu noble 官方 tmux 3.4、libevent-core、libutempter 包，核对官方索引 SHA256，
在独立构建上下文中追加相对路径 COPY 和离线 dpkg 安装层。没有升级其他系统包。
`source_template(..., preinstall_tmux=True, harness_packages=[Path(...)])` 可复用该路径；
调用前需验证包来源和 SHA256，dpkg 仍校验依赖，不联网补包。

验证包括 tmux 会话创建/查询/销毁、80/8080/8081/5902 端口、pulseaudio socket、
Ubuntu 24.04、工作目录和资源。报告及各次失败日志保存在
`runs/qwen35-full89-262k-infra-fixed/template-rebuild/`，原别名发布报告在其
`original-alias/` 子目录；离线包来源与校验值见其中
`offline-tmux/manifest.json`。新 job 使用独立 templates.json 并引用原别名；常用构建清单已更新。
原模板 ID 也保持不变，已有脚本按原别名或原 ID 创建实例均可使用新构建。
旧代理仍未恢复，此次模板重建成功不代表其他任务的运行时下载链路已恢复。
