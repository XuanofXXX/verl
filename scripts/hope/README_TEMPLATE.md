# 共享训练模板

`qwen3_30a3b_template.sh` 接收实验脚本导出的环境变量，然后启动
`verl.trainer.main_ppo`。直接执行会启动训练；本地检查使用 `bash -n` 和下方 CPU 测试。
模型、数据和并行配置应由实验脚本按实际训练节点设置。

## 配置入口和默认值

- `VERL_CONFIG_PATH` / `VERL_CONFIG_NAME` 选择 Hydra 配置，默认 Megatron PPO。
- 命令行 Hydra overrides 保持原始 argv，放在模板参数末尾，优先于模板默认值。
- `TOTAL_TRAINING_STEPS` 非空时按步数运行；否则使用 `TOTAL_TRAINING_EPOCHS`，两者均未设置时默认 500 步。
- `ENABLE_THINKING` 留空时沿用模型模板；设置 true/false 时同时传给数据长度计算和 AgentLoop chat template。
- thinking 模式可设 `THINK_FORMAT_PENALTY=1.0`。规则奖励或奖励模型打分后，末轮助手回复格式错误扣 1 分，格式正确扣 0 分。有效格式要求一对 think 标签，思考和闭合后的正文均非空，支持模板预填起始标签。默认关闭。V1 日志记录 `reward/think_format_valid_ratio`，轨迹记录格式分 `think_format_reward` 和原任务 `acc`。
- Qwen3.5 Code 和 Math bypass（含 R3）入口默认启用 `THINK_FORMAT_CORRECT_ONLY=true`，要求判题返回二元 `acc`。默认 `THINK_FORMAT_PENALTY=0.1`，答对且格式错误才扣分。仅使用这两项时，正确合规、正确不合规、错误分别得 1、0.9、0 分。默认按 `reward` 过滤同分组。复现 Math bypass 旧配置还需设置 `FILTER_GROUPS_METRIC=acc`。恢复旧格式扣分需同时设置 `THINK_FORMAT_CORRECT_ONLY=false` 和 `THINK_FORMAT_PENALTY=1.0`。
- `FILTER_GROUPS_ENABLE` 默认 true，`FILTER_GROUPS_METRIC` 默认 acc；关闭过滤可设 false。
- 默认 actor CP=8、rollout TP=2/DP=4/EP=8。实验脚本可覆盖，须与节点 GPU 数和模型兼容。
- `LOG_PROB_MAX_TOKEN_LEN_PER_GPU` 控制 Actor 重算 old log prob 和 Ref 计算 log prob 的每卡 token 上限。
  `ACTOR_UPDATE_MAX_TOKEN_LEN_PER_GPU` 单独控制 Actor 更新。两者未设置时各自沿用 `PPO_MAX_TOKEN_LEN_PER_GPU` 的有效值。
- `VAL_BEFORE_TRAIN` 默认 false，验证文件为空时关闭验证。
- `CODECONTESTS_LOCAL_CONCURRENCY` 默认 32，显式传到 Ray worker 的运行环境。

`DIST_CKPT_PATH` 未设置时使用模板中的 Qwen3 MCore checkpoint；显式设置为空时
通过 Megatron Bridge 加载 `MODEL_PATH` 的 HF 权重。相关 ALFWorld 入口见
[ALFWorld README](../../examples/alfworld/README.md)。

## 多机 Actor 分配

共享模板启动 Ray 时，用每台机器的 `K8S_NODE_NAME` 注册物理节点。机群取第一个
连字符前的部分，例如 `zw05-data-k8s-gpu-a100-node0040.mt` 属于 `zw05`。
V1 和 fully_async 的多机 Actor 优先使用可用整机最多的机群，数量相同时按机群名排序。
Ray head 可以跑 rollout。独立 rollout 使用剩余 GPU，没有同机群限制。已有实验脚本无需改参数。

在 `log_rank0.log` 搜索 `[actor_placement]` 可查看可用机群和选中的物理节点。
单个机群放不下全部 Actor 时会告警，按机群容量从大到小取机器，最后才用机群未知的节点。
该策略只在作业已分到的机器中选择，不会重新申请机器。单机 Actor 沿用 Ray 默认调度。

## 实验日志

模板优先从环境读取 `WANDB_API_KEY` 和 `SWANLAB_API_KEY`。仅在主目标为 W&B 官方云端且未提供云端密钥时，
模板尝试读取共享盘的 `${VERL_DIR}/../../wandb_local/cloud.key`。该文件应仅对本人可读。
W&B 默认 offline；外部 `WANDB_MODE` 可覆盖。设置非空 `SWANLAB_API_KEY` 时同时启用
SwanLab，默认 cloud；`SWANLAB_MODE` 独立控制，可与离线 W&B 同时使用。

### W&B 云端与本地同时同步

默认由训练进程写一份 offline run，rank 0 用 `wandb beta sync --live` 上传。
主目标由 `WANDB_BASE_URL` 控制，默认是 `https://api.wandb.ai`。双写时保留云端地址和云端凭据。
如果共享盘上存在 `${VERL_DIR}/../../wandb_local/mirror.json`，rank 0 还会并行启动本地上传。
在 CodeLab 的 `wandb_local` 目录运行 `./wandb-local configure` 可生成该文件。
文件权限应为 600，JSON 字段为 `url`、`entity`、`api_key`。不要将文件提交到仓库。
可用 `VERL_WANDB_MIRROR_CONFIG` 指向其他配置文件，显式设为空字符串可单次关闭本地上传。

两个进程读取相同的 run ID 和指标，各自维护同步状态。本地进程单独设置凭据、entity 和代理绕过地址。
检查 `${LOG_DIR}/wandb_sync.log` 和 `${LOG_DIR}/wandb_mirror.log` 确认各自完成情况。
训练退出后最多再等待约 30 秒，失败时保留原始文件。需要补传本地时，在仓库根目录执行

```bash
.venv/bin/python -m scripts.hope.wandb_live_sync --mirror-config ../../wandb_local/mirror.json /path/to/offline-run-xxx
```

上述行为仅适用于模板的实时同步路径。显式指定 `WANDB_MODE=offline` 时还需设置
`VERL_WANDB_LIVE_SYNC=1`。SDK 直接在线模式和设置了 `WANDB_RESUME` 的任务不启动这两个上传进程。

### SwanLab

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
