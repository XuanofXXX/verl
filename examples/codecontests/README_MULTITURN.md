# CodeContests 工具多轮示例

模型通过 `run_codecontests_tests` 工具在 public tests 上运行、调试 Python 程序，最后提交
完整解答。工具反馈不直接提供 RL 奖励；最终回答由本地奖励函数在完整测试集上判分。
整个示例使用本地执行器，不连接远程 sandbox 服务。

## 准备数据

按 [README_DATA.md](README_DATA.md) 下载完整 CodeContests 原始数据，然后生成多轮格式：

```bash
.venv/bin/python -m examples.codecontests.prepare_data \
  --input-dir data/codecontests/raw --multi-turn \
  --output-dir data/codecontests/multiturn
```

生成 train/valid/test Parquet。prompt 和工具参数只使用题面及 public tests，
最终 ground truth 包含 public/private/generated tests；参考解答不进入 prompt。
若使用 checker 数据，参照 [checker 数据准备](../bytedance_codecontests/README_DATA.md)
生成多轮数据，并按 [checker 安装说明](../bytedance_codecontests/README_CHECKER.md)准备依赖。

下载和生成文件位于已被忽略的 `data/`，不提交数据。

## 配置入口

- `agent_loop.yaml`：选择通用 ToolAgentLoop，并启用最终 assistant 回复元数据。
- `tools.yaml`：注册 `run_codecontests_tests` 和本地执行预算。
- `execution_tool.py`：执行 public tests，返回计数和首个失败的有限长度诊断。
- `multiturn_reward.py`：仅对最后一次 assistant 的最终代码块评分。
- `verl/trainer/config/ppo_codecontests_multiturn.yaml`：连接数据、工具、Hermes 格式及奖励函数。

在仓库根目录中，下面命令展示配置选择和数据覆盖；启动前需要按实际模型和硬件补齐
并行、batch、长度和 trainer 模式配置：

```bash
export VERL_DIR="$PWD"
.venv/bin/python -m verl.trainer.main_ppo --config-name ppo_codecontests_multiturn \
  actor_rollout_ref.model.path=/absolute/path/to/model \
  data.train_files="$PWD/data/codecontests/multiturn/train.parquet" \
  data.val_files="$PWD/data/codecontests/multiturn/valid.parquet"
```

当前工具格式是 Hermes，适用于能按该格式调用工具的模型。默认最多 3 轮 assistant，
每次最多并行调用 1 个工具；提示词要求最多 2 次工具调用，然后提交最终 Python 代码。
工具响应长度配置按当前 ToolAgentLoop 的字符截断规则解释。

## 工具与奖励语义

工具仅接收该题的 public tests。反馈包含通过/执行/总用例数和第一个失败的输入、
期望输出、stdout、stderr 及状态。没有 public tests 时明确返回无可用示例，不当作通过。

每调用默认每测试最多 5 秒、整个测试序列最多 30 秒、排队最多 60 秒、地址空间 1 GiB、
输出各 1 MiB，代码最多 65536 字符。原题 `time_limit_seconds` 存在时替代单测试默认时限。
诊断字段默认最多 512 字符。全局并发设置见 [本地奖励说明](README_LOCAL_REWARD.md)。

最终奖励只读取 `extra_info.last_assistant_response`：

- 不使用工具反馈或更早的一次正确代码代替最终提交。
- 最后一轮被截断、仍是 tool call、仅含未结束 thinking，或最后一个代码块未闭合时得 0。
- 正确率使用完整 ground truth，全部测试通过才得 1，首次失败后停止。
- 记录工具调用数、排队与执行耗时；执行基础设施故障向上传播，不伪装成错误答案。

Qwen3.5 的 `scripts/hope/qwen35/run_qwen35.sh` 会让 `require_think_close` 跟随
`data.apply_chat_template_kwargs.enable_thinking`。开启思考时，起始标记可以在 prompt 里。
CodeContests 训练和 LiveCodeBench 验证只判最后一个 `</think>` 后的代码，缺少结束标记时跳过判题。
训练中的格式扣分仍在基础分上另计。关闭思考时可以直接提交代码。

通用 ToolAgentLoop 新选项 `emit_last_assistant_response` 默认关闭，仅在该示例配置中
开启。reward manager 需要把 agent 的 extra fields 传给奖励函数；本示例沿用默认 naive manager。

## Qwen3.5 排名集的临时隔离

默认训练集从 `codecontests_ranked_psx27o1xrw45n801` 派生，排除 checker 反复超时的
`extra_info.index=8568`，保留其余 6538 题的顺序和内容。原始数据、公开样例库和验证集保持不变。
其他 checkout 如只有原始排名集，可在仓库根目录使用以下命令生成训练文件。

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import pyarrow.parquet as pq

source = Path("data/codecontests_ranked_psx27o1xrw45n801")
target = source.with_name(source.name + "_quarantine_8568")
data = pq.read_table(source / "train.parquet")
keep = [str(row["index"]) != "8568" for row in data["extra_info"].to_pylist()]
assert len(data) == 6539 and sum(keep) == 6538
target.mkdir(exist_ok=True)
with (target / "train.parquet").open("xb") as out:
    pq.write_table(data.filter(keep), out, compression="zstd")
PY
```

## 本地测试

```bash
.venv/bin/python -m pytest -q \
  tests/utils/reward_score/test_codecontests_multiturn_on_cpu.py \
  tests/experimental/agent_loop/test_codecontests_tool_loop_on_cpu.py
```

测试使用脚本化 CPU 模型响应，覆盖真实工具状态机、local runner、最终评分、隐藏测试隔离、
错误诊断、预算/取消与配置拼接。不会调用实际模型或远程服务，也不替代完整 GPU 训练验证。
