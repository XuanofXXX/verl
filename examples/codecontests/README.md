# CodeContests 本地训练示例

将 [deepmind/code_contests](https://huggingface.co/datasets/deepmind/code_contests) 的
stdin/stdout 编程题接入 verl，支持单轮最终解答评分和工具多轮调试。
示例使用节点本地 Python 执行器，不需要 Hope 或远程 sandbox 服务。
在仓库根目录操作，复用已有 `.venv`。

## 准备顺序

1. 按 [数据下载与准备](README_DATA.md)下载完整原始 Parquet 分片并转换成 verl 格式。
2. 若使用普通 token 比较，直接使用[本地奖励函数](README_LOCAL_REWARD.md)。
3. 若需要多解或浮点容差，按 [checker 数据说明](../bytedance_codecontests/README_DATA.md)
   匹配同题 checker，再按 [checker 安装说明](../bytedance_codecontests/README_CHECKER.md)
   准备固定版本 testlib 和 C++ 编译器。
4. 需要模型调用工具调试时，按 [多轮工具示例](README_MULTITURN.md)准备多轮数据并配置
   agent、工具、奖励和 trainer。

下载命令、原始数据位置、转换参数及 train/valid/test 输出位置均在对应数据 README 中。
下载文件、生成数据和评测结果应放在已被 Git 忽略的 `data/`；不提交数据和模型。

## 功能入口

| 功能 | 入口 | 说明 |
| --- | --- | --- |
| 原始数据转换 | `prepare_data.py` | 本地分片完整性检查，单轮/多轮记录，保留时间限制 |
| 旧数据补时间限制 | `add_time_limits.py` | 按原题号和题名核对，生成新目录和 manifest |
| 独立执行 | `local_runner.py` | 用例隔离进程、资源限制和有限长度诊断 |
| 本地评分 | `local_scoring.py` | 本地二元正确率与首个失败详情 |
| 单轮训练奖励 | `local_reward.py` | 节点并发队列，完整测试全部通过才得 1 |
| 已有解答评测 | `evaluate_local.py` | 读取 Parquet 中的题目，评测 Python 文件或回复文本 |
| 多轮工具 | `execution_tool.py`、`tools.yaml` | 只执行 public tests，反馈不直接计入 RL 奖励 |
| 多轮最终奖励 | `multiturn_reward.py` | 只评估最后一次 assistant 的最终代码块 |
| 多轮 agent | `agent_loop.yaml` | 使用通用 ToolAgentLoop，开启最终回复元数据 |

模型只看到题面；多轮工具仅获得 public tests。最终 ground truth 保留原始
public/private/generated tests。参考解答和隐藏测试不写入 prompt 或工具反馈参数。
文件输入输出题和没有测试的题会被排除。

没有 checker 时按空白分词精确比较，不提供浮点容差；有 checker 时以该题 checker 判定。
本地子进程有资源限制，但不提供文件系统或网络隔离，细节见
[执行器说明](README_LOCAL_RUNNER.md)。

## 训练配置

checker 数据和 Qwen3.5 工具格式的独立训练配置见 [训练入口说明](README_TRAINING.md)。
不需要运行预筛选、审计或任何提交平台脚本。

## 验证

```bash
.venv/bin/python -m pytest -q \
  tests/utils/reward_score/test_codecontests_local_reward_on_cpu.py \
  tests/utils/reward_score/test_codecontests_multiturn_on_cpu.py \
  tests/experimental/agent_loop/test_codecontests_tool_loop_on_cpu.py
```

测试使用合成数据和脚本化 CPU 模型响应，不会下载数据、调用实际模型或启动 GPU 训练。
下载/预处理不需要先启动训练。GPU 并行、模型路径、batch 和长度仍须按实际环境配置。
