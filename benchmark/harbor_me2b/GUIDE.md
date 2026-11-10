# Terminal-Bench 模板构建、交互与评测指南

本文以仓库根目录为命令工作目录。入口是 `benchmark/harbor_me2b`，任务源为 `benchmark/terminal-bench-2`。当前目标是 89 个任务各有独立模板。构建状态以 `runs/all-templates/tasks/*.json` 和 `build.log` 为准；不能把“已提交”视为构建成功。

## 1. 环境与鉴权

复用 `.venv-harbor`（Python 3.12、Harbor 0.24.0、mt-e2b 0.0.7）；模型服务使用原 `.venv`。新机器安装步骤见 README 的安装节。不要安装同名的旧 `harbor==0.1`，也不要用曾被构建服务拒绝的 SDK 开发版。

```bash
export PYTHONPATH="$PWD/benchmark${PYTHONPATH:+:$PYTHONPATH}"
# 通过团队凭据管理方式设置 E2B_API_KEY，不写进代码、配置、日志。
export NO_PROXY="${NO_PROXY:+$NO_PROXY,}localhost,127.0.0.1,.sankuai.com"
export no_proxy="${no_proxy:+$no_proxy,}localhost,127.0.0.1,.sankuai.com"
```

SDK 从 `/data/webapps/appenv` 读取公司环境。公司域名走直连；下载 GitHub 等资源时，在沙箱内配置可从沙箱访问的 HTTPS 代理。宿主机 localhost 代理无法直接在沙箱内使用。保留已有内网绕过规则，不全局清空代理。

## 2. 镜像、模板与缓存

Docker 镜像描述初始文件系统；平台模板是完成依赖安装和可选服务启动后的快照，包含进程状态；Sandbox 是从模板恢复的独立实例。模板构建一次，多次创建实例用于评测或 rollout。

**所有构建保留缓存**：`Template.build(..., skip_cache=False)`，不调用 `.skip_cache()`，COPY 不设置 `force_upload=True`。相同命令和文件内容可以复用团队层缓存。已经成功且未改变的任务模板直接复用，不需要反复运行 apt。构建器日志可查看实际缓存命中；没有命中不能伪称命中。

运行时下载的缓存不自动回写模板。不要在完成解题后的实例上制作公共初始快照，否则会泄漏答案和上个 episode 的状态。原始 Dockerfile 未固定的 apt 包版本和网络内容仍可能变化；保留缓存能减少漂移，但不能代替镜像 digest 和依赖锁定。

## 3. 基础环境与构建

用户要求保留原始环境，不把 Ubuntu 替换成 Debian，或把官方 Python 镜像替换成随意安装的解释器。目前确认的干净基础模板：`ubuntu_24`，ID `d1m1ygwovdpsqmhabbj4`，Ubuntu 24.04.2。不要使用含 CUDA/TensorRT 的旧 `ubuntu2404` 或诊断用 `base`。

所有缺失基础镜像统一通过 `docker.1ms.run/library/` 拉取，配置清单见 `base-images.json`。Ubuntu 继续复用已验证的 `ubuntu_24`。

| 原始基础镜像 | 任务数 | 拉取地址 | 模板别名 |
| --- | ---: | --- | --- |
| ubuntu:24.04 | 39 | 已有干净模板 | ubuntu_24 |
| python:3.13-slim-bookworm | 41 | `docker.1ms.run/library/python:3.13-slim-bookworm` | `tb2-base-python-3-13-slim-bookworm` |
| python:3.10-slim-bookworm | 2 | `docker.1ms.run/library/python:3.10-slim-bookworm` | `tb2-base-python-3-10-slim-bookworm` |
| python:3.11-slim | 2 | `docker.1ms.run/library/python:3.11-slim` | `tb2-base-python-3-11-slim` |
| python:3.11 | 1 | `docker.1ms.run/library/python:3.11` | `tb2-base-python-3-11` |
| debian:13.0-slim | 2 | `docker.1ms.run/library/debian:13.0-slim` | `tb2-base-debian-13-0-slim` |
| debian:bullseye-slim | 2 | `docker.1ms.run/library/debian:bullseye-slim` | `tb2-base-debian-bullseye-slim` |

Python 3.13 已经通过该入口构建成功；Python 3.10 首次拉取出现 connection reset，需保留缓存重试。其他镜像按清单自动构建，实际状态以 `runs/all-templates/bases/*.json` 为准。镜像代理解决拉取路径问题，不改变原始镜像名称和版本；浮动 tag 的历史 digest 一致性仍须核对。

```bash
PYTHONPATH=benchmark .venv-harbor/bin/python -m harbor_me2b.build_bases \
  --registry docker.1ms.run/library
```

单项失败会记录错误并继续下一项，不阻断全部基础镜像。只重试某项时使用 `--image`，该参数可以重复指定；始终保留平台缓存。

现有 Ubuntu 批量入口（3 个并发构建，CPU/内存沿用 task.toml 清单）：

```bash
.venv-harbor/bin/python -m harbor_me2b.build_ubuntu_batch \
  --base ubuntu_24 --alias-prefix tb2-u24 \
  --output benchmark/harbor_me2b/runs/all-templates/tasks
```

当前这批已启动，不要同时重复启动。每题写入 `<task>.log`、`<task>.json`。相同目录重跑会复用成功记录并重试失败任务；必须先核对平台模板仍存在，且源文件、基础模板和资源未改变。现有成功记录仅校验基础别名，没有内容指纹，修改源文件后需要单题显式重新构建。不要删除平台缓存。旧 `runs/ubuntu_24/tasks/halt.json` 是此前限制十题的历史记录，当前批次使用新目录。

单题源码构建：

```bash
.venv-harbor/bin/python -m harbor_me2b.build_source \
  benchmark/terminal-bench-2/extract-elf \
  --base ubuntu_24 --alias tb2-u24-extract-elf \
  --manifest benchmark/harbor_me2b/runs/qwen35-tb2/templates.json \
  --allow-base-substitution
```

该开关确认通过公司模板替代 Docker FROM；并不证明与发布镜像逐字节相同。生成记录默认 `official_environment=false`，Harbor 后端会拒绝这些未验证映射。正式接入前核对基础来源、任务文件、依赖、工作目录、服务和资源，保留审查记录，再生成批准使用的独立映射。先前十题采用 `runs/ubuntu_24/pilot-templates.json`，有源码重建来源记录，不声称原镜像 digest 一致。

构建器支持单阶段 RUN/COPY/ENV/ARG/WORKDIR/USER，以及显式 ready 检查的 CMD。COPY 会创建目标目录。以下情况不可静默略过：

- `financial-document-processor` 是多阶段构建，包含外部 uv 镜像 COPY；必须实现独立阶段和只复制最终产物，不能把原始文件名/构建脚本留给 agent。
- `reshard-c4-data` 有跨镜像 COPY；需要对应固定版本的外部镜像产物。
- `install-windows-3.11` 启动 supervisor 等服务；必须检查服务实际就绪及沙箱所需虚拟化能力，不能仅忽略 CMD。
- `custom-memory-heap-crash` 编译 GCC，耗时长；复用已有下载和编译层，不通过改编译参数或 CPU 配额改变任务。

每个模板至少验收：平台 ready、实例可创建、OS/Python 版本、任务文件和权限、cwd、服务、CPU/内存、可用磁盘、原始 verifier 的依赖下载。平台注入 envd 等组件且使用平台内核，不能承诺完整 Docker 隔离环境等价。模板创建接口未提供与 task.toml 完全一致的磁盘配额控制。

## 4. 创建、交互和销毁

构建父模板使用**别名**；本平台曾在 from_template(ID) 时返回不存在。运行实例可使用模板 ID 或别名；已验证模板优先记录 ID，避免别名被覆盖造成漂移。

```python
import os
from me2b import Sandbox

sandbox = Sandbox.create(
    'tb2-u24-configure-git-webserver',
    api_key=os.environ['E2B_API_KEY'],
    timeout=3600,
)
try:
    sandbox.files.write('/tmp/input.txt', 'hello\n')
    result = sandbox.commands.run(
        'cat /tmp/input.txt; pwd',
        user='root', cwd='/app', timeout=30,
        envs={'EXPERIMENT': 'example'},
    )
    print(result.stdout)
    print(sandbox.files.read('/tmp/input.txt'))
    sandbox.set_timeout(3600)  # 长会话需周期续租
finally:
    sandbox.kill()
```

命令非零退出可能抛出 SDK CommandExitException，不能当作通信失败自动重放。每次传 cwd/env；上次命令的 `cd`、`export` 不跨调用保留，文件修改会保留在当前实例。长命令使用 SDK background 句柄并限时等待，取消时 kill；不要在超时后让旧进程继续改文件。Harbor 后端已实现上述处理。

单次租期上限 3600 秒。Harbor 每租期的三分之一续租，任务总时限由 Harbor 单独控制。SDK 直接调用者也要管理续租和 finally 清理。二进制文件按字节传输，目录通过 tar 传输并保留执行位和相对符号链接；不要把模型输出当成可信本地解包路径。

## 5. Harbor 评测与本地 Qwen

先用 oracle 跑原任务及原 verifier，验证环境链路：

```bash
.venv-harbor/bin/harbor run \
  --path benchmark/terminal-bench-2/configure-git-webserver --agent oracle \
  --env harbor_me2b:Me2BEnvironment \
  --ek template=tb2-u24-configure-git-webserver --ek sandbox_timeout=3600 \
  --jobs-dir /tmp/tb2-jobs --job-name git-oracle --max-retries 0
```

测试依赖需要外网时，使用 JSON job 的 `environment.env` 配置沙箱 HTTPS 代理；参照 `runs/ubuntu_24/pilot10-job-r2.json`。不要更改 verifier 来绕过网络问题后报告正式分数。

本地模型服务先确认 GPU 空闲，再启动（设备号按实际情况选择）：

```bash
CUDA_VISIBLE_DEVICES=2,3 bash benchmark/harbor_me2b/serve_qwen35.sh
```

模型为本地 Qwen3.5-35B-A3B；脚本采用 TP=2、BF16、32768 上下文，服务地址 `http://127.0.0.1:18080/v1`，served model 为 `qwen35-35b-a3b`。共享文件系统加载权重可能需要数分钟，API ready 后才提交任务。模型进程和 sandbox 生命周期分别管理，不清理他人的 GPU 作业。

```bash
export OPENAI_API_KEY=local-vllm
export LITELLM_LOCAL_MODEL_COST_MAP=True
.venv-harbor/bin/harbor run --config benchmark/harbor_me2b/runs/ubuntu_24/pilot10-job-r2.json
```

重跑应复制配置并修改 job_name，避免与已有结果重名。全量配置由 `prepare_tb2` 生成，但只有全部任务映射均通过验证时才可称全量评测；不能跳过缺失模板后把结果当作 89 题成绩。

2026-10 的十题联调结果为 3/10，5 题 agent 超时；10 个 verifier 实际执行、实例全部销毁。它是十题子集结果。证据在 `runs/ubuntu_24/pilot10-final.json` 和 `pilot10-results.csv`。

## 6. 后续 RL 接入约定

复用的是模板和环境后端。训练使用独立训练任务集，TB2 保留为 held-out 评测集；任务包含禁止进入训练语料的 canary，不能将这里的题目、答案或评测轨迹混入训练数据。

每个 episode：选择训练任务模板 → 创建新实例 → 上传该任务输入 → 执行 agent 工具调用 → 在受控 verifier 阶段评分 → 保存轨迹/reward/异常 → finally 销毁。并行 rollout 每个独立实例；不能只清空 `/app` 就视为 reset，后台进程、Git 配置和系统文件也可能被修改。

环境观测应包含 stdout/stderr/exit_code、截断标记和超时；保留命令长度、单步时间、总步数和输出字节上限。区分模型失败、任务得分 0、基础设施失败，基础设施失败不要直接训练成负奖励。参考解和隐藏 verifier 不进入 agent 的观测。

本目录提供 Harbor 环境适配，并未实现 verl rollout worker 或训练调度器。接入时需要处理异步并发、实例配额、取消、续租、幂等清理、奖励回传和独立评测；模板不会自动变成训练环境接口。先用单 episode 验证状态隔离、失败清理和奖励，再扩并发。

## 7. 排错与复现记录

- 构建失败：看单题 log，区分基础模板、指令不支持、网络、磁盘或编译失败；保留缓存后重试。
- 创建时 400：先检查 timeout 是否大于 3600、模板是否 ready。
- GitHub 下载失败：检查沙箱内 HTTPS 代理可达，不使用宿主 localhost 地址。
- 得分 0：查看 verifier stdout/stderr 和 reward 文件，确认测试实际执行；shell 退出码不能替代 reward。
- 记录 task 源版本、原始镜像、基础模板 ID、任务模板 ID/build ID、CPU/内存、缓存策略、日志和验收结论。构建完成不代表任务 oracle 已通过。

代码验证：

```bash
PYTHONPATH=benchmark .venv-harbor/bin/python -m pytest \
  benchmark/harbor_me2b/test_environment.py benchmark/harbor_me2b/test_build_source.py -q
```

刷新全量状态清单（只读构建报告，不提交构建，不自动批准评测映射）：

```bash
PYTHONPATH=benchmark .venv-harbor/bin/python -m harbor_me2b.template_status
```

输出 `runs/all-templates/inventory.json` 包含全部 89 题、模板 ID、构建状态和验收状态。`pending` 表示尚无最终报告，可能排队或正在构建；以构建日志确认。缺失基础环境明确记为 `blocked_missing_base`。

## 8. 从镜像代理自动构建基础模板

2026-10-21 根据用户提供的页面镜像地址，新增 `build_bases.py`。它使用 SDK `Template().from_image()`，无须逐个操作网页。此前 Docker Hub 直连失败不代表该代理地址一定失败；需以实际构建日志为准。

```bash
PYTHONPATH=benchmark .venv-harbor/bin/python -m harbor_me2b.build_bases \
  --registry docker.1ms.run/library
```

默认按顺序构建六种缺失基础镜像，单项失败记录错误并继续其他镜像。只测试一种可加 `--image python:3.13-slim-bookworm`。构建使用 2 CPU / 2048 MiB，任务模板再按各自资源构建；不采用截图中的 8 CPU 配额作为所有任务配额。显式 `skip_cache=False`，保留团队层缓存。

日志在 `runs/all-templates/base-build.log` 和 `bases/*.log`；每项 JSON 保存 source_image、template_id、build_id、运行时版本及错误。再次运行会重新提交构建并复用平台缓存，因此启动前检查已有批次是否仍运行。成功拉取代理镜像不等于验证其 digest 与基准发布时一致；映射到任务前仍需确认来源与版本。该脚本不自动把未验证基础模板加入正式评测映射。

## 9. 基础模板完成后构建全部任务模板

基础模板不含题目依赖和输入文件；还需执行每题 `environment/Dockerfile`，生成独立任务模板。全基础类型入口：

```bash
PYTHONPATH=benchmark .venv-harbor/bin/python -m harbor_me2b.build_tasks --workers 3
```

入口读取 `base-images.json`、`required_bases.json` 和最近查询的 `runs/all-templates/team-templates.json`。启动前更新团队模板查询快照，只有 ready 基础模板对应的题目才提交构建。保留层缓存，已成功且基础别名相同的任务记录直接复用；修改来源后需显式重新构建，当前没有自动内容指纹校验。

Ubuntu 任务别名沿用 `tb2-u24-*`，其他任务使用 `tb2-task-*`。每题仍按 task.toml 资源构建，恢复实例检查 OS/Python 家族和工作目录。`python:3.11` 等浮动发行版标签不被硬编码为 Debian 12。完整依赖与原始 verifier 验收仍独立于基本运行检查。

本次批次日志为 `runs/all-templates/tasks-build.log`，单题结果为 `tasks/*.json`。启动时 Ubuntu 与四种 Python 基础模板 ready，覆盖 85 题；两个 Debian 基础模板为 error，涉及 4 题。多阶段/COPY-from 等未支持指令会明确失败，不被略去。该状态是启动快照，以后续平台与构建日志为准。

## 10. 本地下载后上传任务资源

当构建沙箱无法访问外网时，先在当前机器准备文件：

```bash
HF_ENDPOINT=https://hf-mirror.com PYTHONPATH=benchmark \
  .venv-harbor/bin/python -m harbor_me2b.local_assets
```

下载沿用当前 shell 的代理；必要时先配置本机可达的代理地址。可重复使用 `--task NAME` 只准备指定任务。资源和生成的上下文保存在 `benchmark/harbor_me2b/.local-assets/`，不修改原始任务目录。每题 manifest 记录来源、文件 SHA256、原始源目录和生成目录的内容指纹；`build_tasks` 自动读取并验证，源文件或缓存发生变化时必须重新准备。成功任务的本地上下文指纹变化后会重新构建，平台层缓存仍保留。

当前覆盖 Windows 镜像、query-optimize 数据库、train-fasttext 两个 parquet、reshard-c4-data 的 uv 0.8.15 与 C4 原始分片、financial-document-processor 的 uv 0.8.14 与随机化文档、fix-git 的完整 Git bundle。Windows 使用用户已有 `environment/isos/win311.img`。uv 从原始 GHCR 镜像的 linux/amd64 层提取，校验层 digest 并记录 manifest digest。

reshard 保留原分片处理循环，仅将 datasets 输入改成本地 JSON gzip，依赖安装仍由原 `uv run` 执行。financial 在本地调用原 `randomize_directory` 函数，并比较文档内容哈希；最终上下文只包含随机化文档和 uv 二进制，不包含生成脚本或原始文件名。

fix-git 原 GitHub 地址在 2026-10-22 返回 404。可通过 `--git-source` 指定已核验历史的完整副本；脚本检查非浅克隆、目标提交、父提交和 master 分支，生成 bundle，再于远程执行原有 Git 状态设置步骤。本次使用 `https://github.com/wangsikuan/personal-site.git`，包含 `d7d3e4ba9350f634d92d39ace2b471433ee57d50`；替代来源记录在 manifest，不宣称原始镜像完全等价。

本地准备成功不等于远程构建或 oracle 通过。后续 apt/pip/uv 依赖安装仍可能需要构建沙箱网络。准备完成后沿用第 9 节的构建命令。

## 11. Bullseye 任务切换到 Bookworm

2026-10-22 用户明确要求将 `debian:bullseye-slim` 对应的两个任务
`qemu-alpine-ssh`、`qemu-startup` 改用
`docker.1ms.run/library/debian:bookworm-slim`。
`base-images.json` 保留原始依赖键，记录 `effective_image=debian:bookworm-slim`，
实际模板别名为 `tb2-base-debian-bookworm-slim`。原始任务 Dockerfile 保留用于溯源。
构建适配层将这两题的 `netcat` 包改为 `netcat-traditional`，运行检查改为 Debian 12。
这属于用户批准的发行版替换，不是 Bullseye 镜像的等价重建；QEMU 等软件版本会随发行版变化。

```bash
PYTHONPATH=benchmark .venv-harbor/bin/python -m harbor_me2b.build_bases \
  --image debian:bookworm-slim --registry docker.1ms.run/library
```

base ready 并更新团队模板快照后，原 `build_tasks` 入口会自动使用新的依赖映射。
