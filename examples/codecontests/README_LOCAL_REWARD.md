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
默认排队等待上限为 600 秒。等待者在节点本地按入队时间领取槽位。只有队首扫描槽位锁，
后到的请求不能反复抢占刚释放的槽位。等待者退出后，其临时排队文件可通过文件锁识别并清理。

四机 [CodeContests Muon R3 脚本](../../scripts/hope/qwen35/code_grpo_a2r2_muon_64bs_R3.sh)
将每节点并发设为 48，并给奖励进程设置 `CODECONTESTS_FAST_START=1`。该模式在每个
worker 中获取隔离解释器的包路径，逐用例启动时跳过重复的 site 初始化，恢复包路径和
`exit` 等内置函数。每个用例仍有独立进程、目录和原有资源限制。依赖 .pth 初始化副作用
的库可能有差异，可设为 0 恢复常规启动。C++ checker 的资源限制启动器只依赖标准库，
始终跳过 site 初始化。复跑先确认训练判题日志出现 `fast_start: true` 和预期的 concurrency，
再对比 queue_seconds、execution_seconds、超时和完整题组产出。

### 使用镜像里的 Python 判题

默认沿用奖励 worker 的解释器。要在 Qwen3.5 CodeContests 实验中单独切换判题解释器，
在实际提交的实验脚本调用 `run_qwen35.sh` 前设置以下变量。路径须在每台远端节点上可用。

```bash
export CODECONTESTS_PYTHON=/usr/local/conda/envs/py312/bin/python
```

该参数通过 `reward.worker_env_vars` 传给判题进程，作用于选手程序和 C++ checker
的资源限制启动器。训练、Ray 及 LiveCodeBench 仍沿用原解释器。首次使用时会探测绝对路径、
Python 主次版本和隔离模式下的包路径，日志中可查 `CodeContests interpreter`。启动失败或
主次版本不匹配会抛出基础设施异常。选手程序使用目标解释器自己的第三方包，缺包或版本差异
可能影响判分，切换前需用目标镜像复核。移除变量即可恢复默认。不要修改全局 PATH。

### 排队与执行诊断

未发生长时间排队的正常请求只输出一条 `CodeContests evaluator released`，其中包含排队和执行耗时。
入队和取得槽位时不打印日志。等待期间每 30 秒输出 `waiting`，持有槽位期间每 30 秒刷新节点本地的槽位快照，不向主日志打印心跳。
V1 最终奖励评测记录 `uid`、`session_id`、数据集 `index`（如有）、节点、PID、
线程、槽位、测试总数、当前测试下标（从 0 开始）和已执行数量。
`phase=checker_setup` 表示尚在准备 checker，`phase=test` 表示正在执行测试；
`progress_age_seconds` 表示距最近一次测试阶段更新的秒数。
`code_id` / `case_id` 为源码 / 测试集合的摘要，日志不包含源码和测试内容。

排队超时时，`queue_timeout` 后的 `slot_holder` 记录会列出本节点当前锁持有者的
最近快照（最多约 30 秒前；`reported_at` 为快照时间）。用持有者的 `uid` 和
`session_id` 查找对应 rollout。尚未完成的样本可能未写入 rollout 文件。
异常退出遗留的快照不会被当作有效持有者；不要删除锁文件。
rollout 额外保存 `execution_seconds`，与原有 `queue_seconds` 分开统计。
这些日志在下一次启动加载新代码后生效。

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
