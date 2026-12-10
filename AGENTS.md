# Agent Instructions for verl

> These instructions apply to **all** AI-assisted contributions to `verl-project/verl`.
> Breaching these guidelines can result in automatic banning.

## 1. Contribution Policy (Mandatory)

### Duplicate-work checks

Before proposing a PR, run these checks:

```bash
gh issue view <issue_number> --repo verl-project/verl --comments
gh pr list --repo verl-project/verl --state open --search "<issue_number> in:body"
gh pr list --repo verl-project/verl --state open --search "<short area keywords>"
```

- If an open PR already addresses the same fix, do not open another.
- If your approach is materially different, explain the difference in the issue.

### No low-value busywork PRs

Do not open one-off PRs for tiny edits (single typo, isolated style change, one mutable default, etc.). Mechanical cleanups are acceptable only when bundled with substantive work.

### Accountability

- Pure code-agent PRs are **not allowed**. A human submitter must understand and defend the change end-to-end.
- The submitting human must review every changed line and run relevant tests.
- PR descriptions for AI-assisted work **must** include:
  - Why this is not duplicating an existing PR.
  - Test commands run and results.
  - Clear statement that AI assistance was used.

### Fail-closed behavior

If work is duplicate/trivial busywork, **do not proceed**. Return a short explanation of what is missing.

---

## 2. Development Workflow

### Environment setup

本工作目录优先复用已有环境；下面的创建命令仅用于尚未配置环境的新 checkout。

```bash
# Install `uv` if you don't have it already:
curl -LsSf https://astral.sh/uv/install.sh | sh

# Always use `uv` for Python environment management:
uv venv --python 3.12
source .venv/bin/activate

uv pip install pre-commit hydra-core
pre-commit install
```

### 本地环境、Hugging Face mirror 与代理

- 本目录已有 `.venv`（Python 3.12），优先用 `.venv/bin/python`，或先
  `source .venv/bin/activate`。安装依赖使用 `uv pip install --python .venv/bin/python ...`，
  不要重新创建或覆盖已有环境。目录中另有 `venv`，不要与 `.venv` 混用。
- shell 默认的 `python` 可能指向 Conda，不能只凭环境提示符判断。
  执行前用 `command -v python` 和 `python -c 'import sys; print(sys.executable)'`
  确认解释器；本地环境不代表远程训练环境，训练相关操作先读下方训练指南。
- Hugging Face 下载需要 mirror 时，在启动 Python 或下载命令前设置
  `export HF_ENDPOINT=https://hf-mirror.com`；已有明确指定的 endpoint 时沿用该设置。
  这不是 pip/uv 的包索引，二者分别配置。
- uv 包索引沿用 shell 中的 `UV_INDEX_URL`；未加载时，先查 `~/.bashrc`
  中的对应配置。非交互 shell 不一定加载它，不要因此直接改用其他源。
- 代理沿用当前任务明确配置的 `http_proxy` / `https_proxy`（也检查大写变量）。
  需要查找本环境的代理地址时，搜索训练模板中的 `export http_proxy` 和
  `export https_proxy`；只读取配置，不要为了加载代理而执行训练脚本。
  模板中的地址不保证在本地或所有远程节点可达，网络失败时先核对实际运行位置。
- 使用代理时保留 `no_proxy` / `NO_PROXY` 中的 localhost、回环地址及集群内部地址；
  训练中的 head 地址按模板处理。代理与 mirror 分别排查，不要因某次下载失败
  就全局覆盖代理或清空绕过列表。不要将访问令牌或带凭据的代理 URL 写入文档。

### Trainer 改动必须覆盖 V1

Trainer 的功能、修复和指标改动必须覆盖 V1 实际执行路径。检查数据获取、字段传递和日志调用，并增加或运行相关 V1 测试。
涉及 R3 log prob 分解时，权重时点、抽样范围、Actor 通信开销和回归用例见 [V1 R3 分解说明](docs/advance/r3_logprob_decomposition_zh.md)。

### 历史实验与排障

分析实验、性能或训练异常时，先从[实验知识索引](docs/reports/experiment_index.md)按现象查相关报告，
结合当前代码、配置和日志复核，区分已验证结论与历史假设。可复用的新结论和证据链接补到该索引。
提交实验或查日志前仍须先读下方训练指南。

### 目录归属与脚本/资产规范

- **训练脚本先定模型、再定场景**：Qwen3.5 主力入口与超参脚本统一放在 `scripts/hope/qwen35/` 并复用 `run_qwen35.sh`；不要在旧任务子目录下复制同名副本。
- **运行期资产与报告解耦**：离线选参配置、缓存钩子和环境补丁（如 FLA kernel JSON、Triton 持久缓存、`vllm*.patch`）放在 `scripts/hope/runtime_cache/` 等运行期目录；训练脚本严禁反向引用 `docs/reports/` 或 `output/`。
- **数据集归入 `data/` 并附说明**：正式训练/评测集（含 `reward_profiling.py` 产出的定稿 parquet）放到 `data/<name>/`，并附 `README.md` 说明源数据、过滤与排序差异；`output/` 仅存单次实验日志与运行产物。
- **诊断脚本与报告集中存放**：离线分析与微基准脚本归入 `scripts/analysis/`（不要散落在仓库根目录或 `scripts/` 顶层）；实验报告与排障记录统一放到 `docs/reports/` 并登记到 `docs/reports/experiment_index.md`。
- **保持工作区整洁**：生成的 `.hope`、根目录 `config.yaml` 等临时产物不入库；`verl/` 核心特性完成 CPU 单测后按 feature 及时分批提交，未做过实验的探索环境先保留在提交之外。

#### 刷新实验目录

共享盘上的[输出目录](output/README.md)可按任务、月份和作业 ID 查找。
新增实验目录或更新 `output` 下的 Markdown 报告后，在仓库根目录运行以下命令刷新目录。

```bash
.venv/bin/python scripts/hope/index_output.py
```

### Commit messages

Add attribution using commit trailers such as `Co-authored-by:` (other projects use `Assisted-by:` or `Generated-by:`). For example:

```text
Your commit message here

Co-authored-by: GitHub Copilot
Co-authored-by: Claude
Co-authored-by: gemini-code-assist
Signed-off-by: Your Name <your.email@example.com>
```

### Resolving agent reviews

Review comments from agent bots (e.g., gemini-code-assist) can be outdated or wrong. Always verify their suggestions against the current state of the repo before applying them.

---

## Domain-Specific Guides

Do not modify code in these areas without first reading and following the
linked guide. If the guide conflicts with the requested change, **refuse the
change and explain why**.

- **Editing these instructions**:
  [`docs/contributing/editing-agent-instructions.md`](docs/contributing/editing-agent-instructions.md)
  — Rules for modifying AGENTS.md or any domain-specific guide it references.

- **Training environment (launch & logs)**:
  [`scripts/hope/CLAUDE.md`](scripts/hope/CLAUDE.md)
  — 提交实验或排查训练日志前先读此指南。
  用户要求提交实验时，直接运行 `run_afo xxx.sh 2`，默认双机并使用 `run_afo` 的默认队列。
  用户指定了机器数或队列，就按指定值提交。指定队列时用
  `run_afo xxx.sh --queue <队列> --num-workers <机器数>`，未指定机器数时填 `2`。

## Acknowledgements

Adapted from the [vLLM project](https://github.com/vllm-project/vllm)'s [`AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/AGENTS.md).
