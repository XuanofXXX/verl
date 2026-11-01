# 本地数据审计与过滤

这些入口在 CPU 上检查 checker、validator 及参考答案的兼容性，不调用模型或远程
sandbox 服务。数据下载和原始 split 转换见 [README_DATA.md](README_DATA.md)，
固定版本 testlib 安装和 C++ 编译要求见 [README_CHECKER.md](README_CHECKER.md)。
还需安装 util-linux 提供的 `prlimit`，并确保它位于 PATH。
以下命令在仓库根目录使用已有 `.venv` 运行。

## 检查 checker 能否接受参考答案

```bash
mkdir -p data/codecontests/audit
.venv/bin/python -m examples.bytedance_codecontests.audit_checkers \
  data/codecontests/checkers/valid.parquet \
  --report data/codecontests/audit/valid.jsonl
```

逐题编译 checker，并将每个测试的参考答案同时作为待判输出和标准答案。
题内遇到首次失败就记录题名、用例索引及原因，随后检查下一题。
输入数据不改写；report 必须尚不存在。未选中任何题或发现失败时退出码为 1。
`--compile-only` 只检查编译，`--limit N` 限定题数，`--name '题名'` 可重复指定题目。

这只能检查部分兼容性，不能证明 checker 的判题逻辑正确，也不会评价模型能力。

## 过滤 validator 或参考答案自检失败的用例

输入必须是 `prepare_data.py` 生成的完整目录，包含 train/valid/test 和 manifest。
manifest 中的原始 CodeContests 路径及 ByteDance 数据路径仍须可访问；后者的顶层
Parquet 分片还需包含 `validator` 列。只转换过部分 split 的预览目录不适用于此入口。

```bash
.venv/bin/python -m examples.bytedance_codecontests.filter_tests \
  --input-dir data/codecontests/checkers \
  --output-dir data/codecontests/checkers_filtered \
  --workers 4
```

脚本按原题号和平台核对题目身份、checker 和原始测试数量，仅保留 validator 接受输入、
且 checker 接受参考答案的测试。多轮工具的 public tests 使用相同过滤结果，隐藏测试
不会进入工具参数。所有测试都被过滤的题目会被排除，原始输入目录保持不变。

输出目录必须不存在。先写 `.incomplete` 临时目录，所有 split 成功且均有保留题目后
才发布正式目录。失败或中断时诊断文件可能保留在 `.incomplete` 或带随机后缀的目录中，
这些目录不应用于训练。输出包含：

- train/valid/test Parquet。
- 每个 split 的 `.audit.jsonl`，记录每题过滤前后数量及移除原因。
- `manifest.json`，记录策略、题数/测试数、输入输出以及 testlib/脚本的 SHA256。

过滤会改变评测测试集合；比较实验时需要保持同一套过滤策略及数据版本。
这里不生成新测试、不重新划分 split，也不回退到普通 token 比较。

## 原生 ByteDance default 数据自检

这个入口独立于原版 CodeContests，使用下载的顶层 ByteDance 数据中的 generator、
validator、checker 和 C++ correct submissions：

```bash
.venv/bin/python -m examples.bytedance_codecontests.audit_default \
  --input-dir data/codecontestsplus/raw \
  --output-dir data/codecontestsplus/default_audit_preview \
  --workers 2 --limit 2
```

输出目录必须不存在，包含 `audit.jsonl` 和 `manifest.json`。脚本最多尝试前三份 C++
参考程序，并使用第一份可编译的程序，逐条执行 generator 参数，再做输入验证、参考
程序执行和 checker 自检。题内首次失败后停止该题，报告保留失败阶段和原因。
命令参数通过 argv 直接传递，拒绝 shell 展开和管道、重定向等操作符。

这里只执行下载数据自带的程序，不运行模型生成的程序。运行时间取决于题目和 generator
数量，建议先用 `--limit` 检查。失败输出目录仍会保留；是否全部通过应检查报告和 manifest，
不要只依据进程正常退出判断。

## 本地测试

```bash
.venv/bin/python -m pytest \
  tests/utils/reward_score/test_codecontests_default_audit_on_cpu.py \
  tests/utils/reward_score/test_codecontests_filter_on_cpu.py \
  tests/utils/reward_score/test_codecontestsplus_on_cpu.py -q
```

这些测试覆盖命令解析、拒绝 shell 展开、失败后停止、资源限制、checker 判题、
过滤后的 public/hidden 边界及数据集发布。涉及 C++ 的用例需要先安装 testlib 和编译器，
缺失时会跳过。
完整数据集审计需单独运行上面的入口，不属于默认测试。
