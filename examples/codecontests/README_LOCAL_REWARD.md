# 本地 CodeContests 奖励与命令行评测

这组入口只依赖[本地执行器](README_LOCAL_RUNNER.md)，不导入远程 sandbox 后端。
数据下载、Parquet 格式和隐藏测试的保存方式见 [README_DATA.md](README_DATA.md)。
带自定义 checker 的数据还需按 [checker 说明](../bytedance_codecontests/README_CHECKER.md)
安装 testlib 和 C++ 编译器。所有命令在仓库根目录使用已有 `.venv` 运行。

## 奖励函数

`local_reward.compute_score` 接受 `data_source=codecontests`。模型回复应包含完整的
`python` Markdown 代码块；取最后一个代码块作为提交。没有代码块时得 0 分。

```bash
.venv/bin/python - <<'PY'
from examples.codecontests.local_reward import compute_score

cases = {"inputs": ["19 23\n", "2 3\n"], "outputs": ["42", "5"]}
reply = "```python\nprint(sum(map(int, input().split())))\n```"
result = compute_score("codecontests", reply, cases)
assert result["score"] == 1 and result["evaluated"] == 2
print(result)
PY
```

全部测试通过才得 1，否则得 0；首次失败后停止执行，不只检查前十个测试。
结果包含 score/acc、passed/total/evaluated、超时/运行错误数量、队列等待时间和首个失败
诊断。`first_failure` 是 JSON 字符串，便于经过奖励指标收集路径传递。
原题 `time_limit_seconds` 存在时用于每测试时限，否则默认为 10 秒。

`extra_info.requires_checker=true` 的记录必须保留 checker，缺失时报错，不会回退到
普通 token 比较。checker/基础设施故障及队列超时也会抛出异常，不作为错误答案记 0。

在已配置好的 trainer 启动命令中，将自定义奖励指向：

```text
reward.custom_reward_function.path=/absolute/path/to/verl/examples/codecontests/local_reward.py
reward.custom_reward_function.name=compute_score
```

这两个参数仅选择单轮本地奖励，不替代模型、数据、并行和训练参数配置。

## 节点级并发限制

```bash
export CODECONTESTS_LOCAL_CONCURRENCY=32
```

每个节点默认最多并行执行 32 个回答，使用节点本地 `/tmp/verl-codecontests-<uid>/`
下的文件锁协调线程和进程。修改并发值时须在所有相关进程导入模块前统一设置。
一个回答执行全部测试期间占用一个槽位；进程退出时内核释放锁，锁文件不应被删除。
默认排队等待上限为 600 秒。

## 命令行评测已有解答

```bash
.venv/bin/python -m examples.codecontests.evaluate_local \
  --data data/codecontests/prepared/test.parquet --row 0 \
  --code /absolute/path/to/solution.py \
  --timeout 5 --memory-mb 1024 \
  --output data/codecontests/evaluations/row0.json
```

`--row` 从 0 开始，`--code` 可以是 Python 源文件或含代码块的模型回复。
CLI 使用显式 `--timeout`，默认每测试 5 秒；不自动选择原题时间限制，也不使用训练奖励的
节点并发队列。结果打印到 stdout；提供 `--output` 时还会写入 JSON，已有同名文件会覆盖。
它不调用模型生成解答，不下载数据，也不启动训练。

## 本地测试

```bash
.venv/bin/python -m pytest \
  tests/utils/reward_score/test_codecontests_local_reward_on_cpu.py -q
```

覆盖二元评分、十个以上测试、首个失败详情，以及线程/进程并发限制和进程退出后释放槽位。
本地评分共享逻辑位于 `local_scoring.py`，与远程执行后端分开。
