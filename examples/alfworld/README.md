# ALFWorld 文本环境示例

为每条采样轨迹创建独立 TextWorld 环境子进程。模型每次输出一条动作，环境返回观察和
可执行动作列表。训练只对模型 token 计算 loss；成功奖励为 1，失败、步数耗尽或上下文
预算耗尽为 0。环境异常和模型服务错误会向上传播，不会伪装成零奖励。
本入口不调用 expert policy，也不使用视觉模拟器。

## 下载任务与生成 Parquet

以下命令在仓库根目录运行，复用已有 `.venv`。训练节点使用的 Python 环境也需安装依赖：

```bash
uv pip install --python .venv/bin/python -r examples/alfworld/requirements.txt
export ALFWORLD_DATA="$PWD/data/alfworld/raw"
.venv/bin/alfworld-download --data-dir "$ALFWORLD_DATA"
.venv/bin/python -m examples.alfworld.prepare_data \
  --data-root "$ALFWORLD_DATA" --output-dir data/alfworld --workers 8
```

数据由已安装的 [ALFWorld 官方下载器](https://github.com/alfworld/alfworld)
从其 GitHub release 下载。原始任务解压到 `$ALFWORLD_DATA/json_2.1.1/`，包含
`train`、`valid_seen` 和 `valid_unseen`。官方下载器还会下载检测模型，本示例不使用该模型。
下载沿用当前网络和代理配置；不要为了安装依赖更改当前包索引。

预处理使用官方可解任务筛选，并实际 reset 每个游戏生成初始 prompt，输出：

- `data/alfworld/train.parquet`
- `data/alfworld/valid_seen.parquet`
- `data/alfworld/valid_unseen.parquet`

`--workers` 控制并发环境数，默认 1；每个游戏仍运行于独立子进程，输出顺序不受并发影响。
不要同时向同一输出目录运行多个预处理进程。Parquet 保存游戏的绝对路径，所以原始任务
必须在所有训练节点上以同一路径可见；移动原始任务后需要重新预处理。
`data/` 已被 Git 忽略，下载文件和生成的 Parquet 都不提交。

## 接入 trainer

配置入口是 `verl/trainer/config/ppo_alfworld_trainer.yaml`，继承现有 Megatron PPO 配置。
`examples/alfworld/agent_loop.yaml` 设置每条轨迹最多 50 个动作、每次最多生成 128 tokens。
可以在已配置好模型、并行参数和 GPU 资源的训练环境中使用：

```bash
export VERL_DIR="$PWD"
.venv/bin/python -m verl.trainer.main_ppo --config-name ppo_alfworld_trainer \
  actor_rollout_ref.model.path=/absolute/path/to/model \
  data.train_files="$PWD/data/alfworld/train.parquet" \
  'data.val_files=[data/alfworld/valid_seen.parquet,data/alfworld/valid_unseen.parquet]'
```

上面是配置入口示例；模型、并行方式、batch、长度和 trainer 模式需要按实际硬件配置。
多轮路由采集开启时，agent 会对齐每一轮的路由快照、保留已有动作对应的路由，
并用 `-1` 标记尚无路由的 token；缺失或不对齐的路由数据会报错。
本实现展示 admissible actions，比较实验时应保持这一设置一致。

## 训练脚本

在完成上面的依赖安装、数据下载和预处理后，可以使用以下实验脚本。
脚本通过 `VERL_DIR` 选择 checkout；训练节点须能访问模型、Parquet 和原始游戏路径。
Qwen3.5 和 Ling3 脚本支持用 `MODEL_PATH` 覆盖本地模型目录，模型权重需事先准备。

| 脚本（相对于 `scripts/hope/`） | 设置 |
| --- | --- |
| `alfworld/qwen35_grpo_alfworld.sh` | Qwen3.5，V1 separate_async，actor/rollout 各 1 节点 |
| `alfworld/qwen35_grpo_alfworld_sync.sh` | Qwen3.5，同步训练 |
| `alfworld/test_qwen35_grpo_alfworld.sh` | separate_async 性能采集，默认第 5 步 |
| `alfworld/test_qwen35_grpo_alfworld_sync.sh` | 同步性能采集，默认第 5 步 |
| `alfworld/ling3_grpo_alfworld.sh` | Ling3，V1 separate_async，每步限制过滤的 prompt 数 |
| `alfworld/ling3_grpo_alfworld_R3.sh` | Ling3，上述配置启用 R3 |
| `alfworld/ling3_grpo_alfworld_no_filter.sh` | Ling3，关闭组过滤 |
| `routing_regret/qwen3_30a3b_grpo_alfworld.sh` | Qwen3，关闭路由采集和 replay |
| `routing_regret/qwen3_30a3b_grpo_alfworld_R3.sh` | Qwen3，开启路由采集及 R3 |

所有脚本调用共享模板 `scripts/hope/qwen3_30a3b_template.sh`，并转发命令行中的
Hydra override。Qwen3 使用模板的本地 MCore checkpoint 默认值；Qwen3.5 和 Ling3
显式清空 `DIST_CKPT_PATH`，通过 Megatron Bridge 加载 HF 权重。

```bash
export VERL_DIR="$PWD"
MODEL_PATH=/absolute/path/to/Ling-3.0-tiny \
  bash scripts/hope/alfworld/ling3_grpo_alfworld.sh --check
# 在已分配 GPU 的训练环境中执行；该命令会真正启动训练。
MODEL_PATH=/absolute/path/to/Ling-3.0-tiny \
  bash scripts/hope/alfworld/ling3_grpo_alfworld.sh trainer.total_training_steps=10
```

性能采集脚本默认开启 Torch profiler 和 GPU CSV 采样，使用 `PROFILE_ENABLE=false`
关闭；结果保存在本次训练日志目录的 `profile/` 下。文件名中的 `test_` 表示性能实验，
不是本地单元测试。平台提交器 `run.sh` 需在已有集群环境中另行配置。

Ling3 的过滤上限由 `FILTER_GROUPS_MAX_FILTERED_PROMPTS_PER_STEP` 设置，默认为
`TRAIN_BATCH_SIZE`；达到上限后接收后续完成组，包括零方差组。设为 0 表示不限过滤数；
`no_filter` 脚本则完全关闭组过滤。

## 本地验证

```bash
uv pip install --python .venv/bin/python pytest pytest-asyncio
.venv/bin/python -m pytest tests/experimental/agent_loop/test_alfworld_on_cpu.py \
  tests/scripts/test_alfworld_launchers_on_cpu.py -q
```

默认测试使用模拟模型服务和环境，覆盖多轮 mask、logprob/路由对齐、终端奖励、步数及
长度上限、非法动作和环境隔离。真实游戏测试默认跳过；下载任务后可选择一个游戏开启：

```bash
ALFWORLD_TEST_GAME=/absolute/path/to/game.tw-pddl \
  .venv/bin/python -m pytest tests/experimental/agent_loop/test_alfworld_on_cpu.py -q
```

真实游戏测试会在两个独立子进程中重放该游戏的 walkthrough，检查成功奖励和进程清理。
CPU 检查不代表完整 GPU 训练已经验证。

若机器报告 `GLIBCXX_3.4.29 not found`，需要在启动 Python 前把兼容的 `libstdc++.so.6`
所在目录加入 `LD_LIBRARY_PATH`；具体路径取决于运行节点，不要照搬其他机器的设置。
