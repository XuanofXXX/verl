# 独立本地 Python 执行器

`local_runner.py` 在 Linux 上逐用例执行 Python stdin/stdout 程序，不连接远程
sandbox 服务。每个测试使用全新的解释器进程和临时目录，并设置时间、内存和输出限制。
资源限制不提供文件系统或网络隔离。

## 数据和依赖

执行器使用当前 Python 的标准库。只有使用自定义 C++ checker 时，才需要按
[checker 安装说明](../bytedance_codecontests/README_CHECKER.md)准备 testlib 和编译器。
原始 CodeContests 下载及 Parquet 转换见 [数据准备说明](README_DATA.md)。
执行器本身不下载数据或依赖，也不加载模型。

## 调用

在仓库根目录使用已有 `.venv`：

```bash
.venv/bin/python - <<'PY'
from examples.codecontests.local_runner import iter_test_results

code = "a, b = map(int, input().split()); print(a + b)"
cases = {"inputs": ["1 2\n", "3 4\n"], "outputs": ["3\n", "7\n"]}
for result in iter_test_results(code, cases, timeout=5, memory_limit_mb=1024):
    print(result["index"], result["passed"], result["status"])
PY
```

`inputs` 和 `outputs` 必须是等长的字符串列表。没有 checker 时按空白分词后精确比较，
不提供浮点容差。带 `checker` 源码字段的 cases 会使用同题 C++ checker 判定。
每条结果含测试编号、状态、耗时、退出码，以及长度受限的输入、期望输出、stdout、stderr
和 checker 诊断。模型程序的异常、超时和错误答案会作为结果返回；checker 编译或运行故障
则向上传播。

`check_correctness(code, cases, ...)` 是返回 `(results, statuses)` 的批量接口；
`stop_on_failure=True` 可以在首次失败后停止，`failure_details` 列表可接收首个失败详情。

## 预算与清理

- `timeout`：单用例墙钟上限，默认 10 秒；原题时间限制不会自动替代这个参数。
- `memory_limit_mb`：地址空间上限，默认 1024 MiB。
- `output_limit_mb`：stdout/stderr 文件大小上限，默认各 8 MiB。
- `diagnostic_chars`：每个诊断字段保留的字符数，默认 1024。
- `total_timeout`：整套测试的总墙钟预算，默认不限。
- `cancel_event`：取消事件；触发后抛出 `CancelledError` 并清理子进程组。

状态包含 `ok`、`wrong_answer`、`runtime_error`、`timeout`、`output_limit` 和
`budget_exhausted`。总预算用完可能提前结束迭代，调用方必须同时核对已执行用例数，
不能把部分用例通过当成整题通过。临时目录和文件在返回每条结果前清理。
子进程使用隔离模式启动，并仅传递运行所需的最小环境。
