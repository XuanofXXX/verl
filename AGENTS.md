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

对 trainer 的功能、修复和指标改动，必须落实到 V1 trainer 的实际执行路径；不能只修改旧版 trainer 或公共函数。检查 V1 的数据获取、字段传递和日志调用，并增加或运行覆盖 V1 路径的相关测试。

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
  — 脚本入口、远程执行模型、`log_rank0.log` 位置、调试约束。debug 训练/日志问题前先读它。

## Acknowledgements

Adapted from the [vLLM project](https://github.com/vllm-project/vllm)'s [`AGENTS.md`](https://github.com/vllm-project/vllm/blob/main/AGENTS.md).
