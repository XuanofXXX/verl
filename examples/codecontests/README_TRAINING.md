# CodeContests 训练入口

本页只描述训练配置，不包含采样预筛选、数据审计或训练平台提交脚本。
使用仓库已有 `.venv`，在仓库根目录运行。

## 数据与奖励依赖

按照 [数据准备说明](../bytedance_codecontests/README_DATA.md) 下载原始题目和 checker 分片，
用 `--multi-turn` 生成训练数据。下面两个配置默认读取：

- `data/codecontests_checkers_multiturn/train.parquet`
- `data/codecontests_checkers_multiturn/valid.parquet`

要使用这些默认位置，转换时将 `--output-dir` 设为 `data/codecontests_checkers_multiturn`。
已有其他输出目录时，直接在训练命令中覆盖 `data.train_files` 和 `data.val_files`，不必重复转换。

本地奖励执行需要按 [checker 依赖说明](../bytedance_codecontests/README_CHECKER.md) 准备
固定版本 testlib 和 C++ 编译器。原始任务、testlib 和模型路径需要在实际运行节点可访问。
多轮工具行为和最终回答评分规则见 [README_MULTITURN.md](README_MULTITURN.md)。

## GRPO + checker 多轮训练

```bash
export VERL_DIR="$PWD"
.venv/bin/python -m verl.trainer.main_ppo \
  --config-name ppo_codecontests_checkers_multiturn \
  actor_rollout_ref.model.path=/absolute/path/to/model
```

配置继承 Megatron 多轮训练入口，使用 Hermes 工具格式及本地最终回答奖励。
默认 GRPO 不需要 critic，V1 trainer 沿用公共配置默认开启。
模型、GPU 数、并行方式、batch、长度等仍须按实际硬件配置，以上只展示独立配置入口。

## Qwen3.5 的 XML 工具格式

```bash
export VERL_DIR="$PWD"
.venv/bin/python -m verl.trainer.main_ppo \
  --config-name ppo_codecontests_checkers_multiturn_qwen35 \
  actor_rollout_ref.model.path=/absolute/path/to/Qwen3.5-model
```

这个变体仅将工具解析格式切换到 `qwen3_coder`，匹配已有 Qwen3.5 XML 工具解析器。
数据、工具、完整测试集评分和 V1 trainer 路径保持继承关系。

在启动 GPU 前，可用 `--cfg job` 仅打印 Hydra 合成配置：

```bash
.venv/bin/python -m verl.trainer.main_ppo \
  --config-name ppo_codecontests_checkers_multiturn_qwen35 --cfg job
```

本地 CPU 测试覆盖配置拼接及实际 V1 入口分派；不代表真实模型的完整 GPU 训练已验证。

## PPO / GAE 与独立 critic

两套独立配置启用 `adv_estimator=gae` 和 critic，gamma/lam 均为 1：

- `ppo_qwen3_30a3b_trainer`：通用 Megatron PPO/GAE，不绑定 CodeContests 数据。
- `ppo_codecontests_checkers_multiturn_qwen35_gae`：继承前面的 Qwen3.5 checker 多轮配置。

```bash
.venv/bin/python -m verl.trainer.main_ppo \
  --config-name ppo_codecontests_checkers_multiturn_qwen35_gae \
  actor_rollout_ref.model.path=/absolute/path/to/Qwen3.5-model
```

critic 从 actor 的 HF backbone 路径初始化，但使用独立的标量 value head，不加载 actor 的
语言模型 MCore 分布式 checkpoint。critic 默认学习率 `1e-5`，开启参数/优化器 offload，
使用 mbridge；block recompute 设置需按实际模型层数和显存调整。

critic 的 minibatch、microbatch、token 预算，以及 TP/PP/VPP/CP/EP/ETP/sequence parallel
都从 actor 配置继承，以匹配共置 Megatron engine 使用的并行进程组。
`ppo_infer_max_token_len_per_gpu` 显式跟随 token 预算，V1 `_setup` 会把它传到 critic engine 的
推理及训练上限；不要只修改旧 trainer 中的同名配置。

验证覆盖实际 V1 critic 配置准备语句和 value head 构造，不会加载真实 HF 模型或创建 Ray/GPU worker。
