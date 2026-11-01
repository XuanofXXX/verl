# 共享训练模板

`qwen3_30a3b_template.sh` 接收实验脚本导出的环境变量，然后启动
`verl.trainer.main_ppo`。直接执行会启动训练；本地检查使用 `bash -n` 和下方 CPU 测试。
模型、数据和并行配置应由实验脚本按实际训练节点设置。

## 配置入口和默认值

- `VERL_CONFIG_PATH` / `VERL_CONFIG_NAME` 选择 Hydra 配置，默认 Megatron PPO。
- 命令行 Hydra overrides 保持原始 argv，放在模板参数末尾，优先于模板默认值。
- `TOTAL_TRAINING_STEPS` 非空时按步数运行；否则使用 `TOTAL_TRAINING_EPOCHS`，两者均未设置时默认 500 步。
- `ENABLE_THINKING` 留空时沿用模型模板；设置 true/false 时同时传给数据长度计算和 AgentLoop chat template。
- `FILTER_GROUPS_ENABLE` 默认 true，`FILTER_GROUPS_METRIC` 默认 acc；关闭过滤可设 false。
- 默认 actor CP=8、rollout TP=2/DP=4/EP=8。实验脚本可覆盖，须与节点 GPU 数和模型兼容。
- `VAL_BEFORE_TRAIN` 默认 false，验证文件为空时关闭验证。
- `CODECONTESTS_LOCAL_CONCURRENCY` 默认 32，显式传到 Ray worker 的运行环境。

`DIST_CKPT_PATH` 未设置时使用模板中的 Qwen3 MCore checkpoint；显式设置为空时
通过 Megatron Bridge 加载 `MODEL_PATH` 的 HF 权重。相关 ALFWorld 入口见
[ALFWorld README](../../examples/alfworld/README.md)。

## 实验日志

模板从外部环境读取 `WANDB_API_KEY` 和 `SWANLAB_API_KEY`，代码中不保存密钥。
W&B 默认 offline；外部 `WANDB_MODE` 可覆盖。设置非空 `SWANLAB_API_KEY` 时同时启用
SwanLab，默认 cloud；`SWANLAB_MODE` 独立控制，可与离线 W&B 同时使用。

SwanLab 继承 W&B 的项目、名称、标签、group、job type、notes 和 workspace。
显式设置相应 `SWANLAB_*` 变量可覆盖继承值，包括显式空字符串。
`SWANLAB_LOG_DIR` 默认 `${LOG_DIR}/swanlog`，兼容旧变量 `SWANLAB_LOGDIR`。

每个节点写 `log_rank<N>.log`；环境快照遮盖上述两个 API Key。当前模板不向共享盘
流式复制或持久保存 Ray 节点日志。`VLLM_STATS_TO_FILE=1`（默认）生成每节点日志配置，
将 vLLM 吞吐统计写入本次运行的 `rollout.log`；设为 0 可关闭该文件配置。
性能采集使用已有 `PROFILE_ENABLE` 等变量，输出位于 `${LOG_DIR}/profile/`。

路由指标按独立的两层分组记录：`routing_drift/*`、`routing_drift_numeric/*` 和
`routing_drift_policy/*`。逐层指标也保持独立分组，避免 tracking backend 折叠不同含义。

## CPU 检查

在仓库根目录复用已有环境运行：

```bash
bash -n scripts/hope/qwen3_30a3b_template.sh
.venv/bin/python -m pytest -q \
  tests/scripts/test_hope_template_on_cpu.py \
  tests/scripts/test_hope_tracking_on_cpu.py \
  tests/scripts/test_alfworld_launchers_on_cpu.py \
  tests/trainer/ppo/v1/test_v1_router_metrics_on_cpu.py
```

测试只提取配置片段或模拟模型/日志后端，不执行集群 bootstrap，不提交远程任务。
它们不能替代 GPU 上的完整训练验证。
