# 训练环境指南 (scripts/hope)

> 本文件描述 MoE RL 训练环境的脚本入口、日志位置和调试约束。
> debug 时优先读本文件，不要让用户重复解释环境。

## 1. 脚本入口

所有训练脚本都在 `scripts/hope/` 下。三层结构：

1. **模板（真正的入口）**：`scripts/hope/qwen3_30a3b_template.sh`
   - 所有 verl / Megatron / Ray / vLLM 的并行、超参、数据路径配置都在这里。
   - 末尾启动 `python3 -m verl.trainer.main_ppo`（单机直接 python 启动；多机走 `ray job submit`）。
   - 再往下就是 verl 仓库本身的内容（`verl/trainer/`, `verl/workers/` 等）。

2. **实验脚本（只设环境变量）**：例如 `qwen3_30a3b_grpo_gsm8k.sh`、`qwen3_30a3b_grpo_dapo.sh`
   - 只 `export` 一组环境变量（`RUN_PREFIX`、`ROUTING_REPLAY_MODE`、长度、batch、并行等），然后 `bash qwen3_30a3b_template.sh`。
   - 新实验 = 复制一个 .sh 改 env，不要改模板。

3. **提交器**：`scripts/hope/run.sh <name>.sh [queue] [num_workers]`
   - 用 `template.hope` 做 sed 替换生成 `<name>.hope`，然后 `exec hope run <hope> --creator=xiachunxuan` 提交到远程计算平台。
   - queue 可选：`llm` / `yiyao` / 空(默认 `root.zw05_training_cluster.hadoop-peisongpa.open_training`)。
   - 提交后任务在远程跑，本地无法干预。

提交一个实验的完整命令：
```bash
cd scripts/hope
bash run.sh qwen3_30a3b_grpo_gsm8k.sh          # 默认队列，2 workers
bash run.sh qwen3_30a3b_grpo_gsm8k.sh yiyao 4  # yiyao 队列，4 workers
```

## 2. 远程执行模型 / 日志在哪看

**所有任务都在远程计算平台 (hope/AFO) 上执行，本地无法查看远程的任何东西**：
- 没有 `ray status` / `ray show` / 远程 `nvidia-smi` / 交互式 shell。
- 唯一能看的是任务把日志写回共享盘 (dolphinfs) 后的本地文件。

日志目录 = `${OUTPUT_DIR}/${exp_name}`，其中 `exp_name = ${time_stamp}_${RUN_NAME}[_${AFO_APPID}]`。
- 模板会在 `verl/output/${exp_name}` 建软链指向 LOG_DIR，方便查看。
- `OUTPUT_DIR` 随队列变：默认队列 → `xiachunxuan/code/verl/output`；`yiyao` 队列 → `hadoop-hmart-peisongpa/.../xiachunxuan/verl/output`。

LOG_DIR 下的文件：
| 文件/目录 | 内容 |
|---|---|
| **`log_rank0.log`** | **主日志**。rank0/head 节点：env dump + train cmd + nvidia-smi + 训练 stdout/stderr。debug 优先看这个。 |
| `ray_logs/` | `session/head_stream.log`(运行期 tail -F 流式拷贝 ray 日志，跨机可见)、`session_N/worker_stream.log`(各 worker 同)、`worker_N_bootstrap.log`(多机 worker 启动)、`persisted/`(ray stop 前兜底拷贝全量 ray 日志) |
| `tensorboard_logs/` | tensorboard 指标 |
| `checkpoint/` | save_freq 保存的 ckpt |
| `rollout_data/`, `val_data/` | rollout / 验证中间数据 |
| `wandb/` | wandb offline run（训练后 sync） |
| `run_template_<appid>.sh` | 本次实际跑的模板拷贝（含所有 env 展开值） |

找最新一次 run 的日志：
```bash
ls -lt /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/output/ | head
# 然后
tail -f .../output/<exp_name>/log_rank0.log
```

## 3. 调试约束（重要）

- **跑实验很贵**：卡要排队，一次实验从排队到出结果可能很久。**能看代码解决的 bug 就看代码**，不要轻易起实验。
- **只能通过 shell 脚本打印变量**：想看某个变量值，在 `qwen3_30a3b_template.sh` 或实验 .sh 里加 `echo "VAR=$VAR"`，它会被重定向进 `log_rank0.log`。没有交互式 debugger，没有 `ray show xxx`，本地无法 attach 远程进程。
- **快速 debug 开关**：`DEBUG=1 bash <exp>.sh`（或在 run.sh 前 `export DEBUG=1`）会开 NCCL debug 日志、设 `val_before_train=false` 跳过训练前评估、关 dedup 日志。
- 排查 hang/NCCL 问题：看 `log_rank0.log` 末尾 + `ray_logs/persisted/*.err`；NCCL debug 文件在 `output/nccl.%h.%p.log`（仅 DEBUG=1 时生成）。

## 4. 常用环境变量（在实验 .sh 里设，再调模板）

| 变量 | 默认 | 说明 |
|---|---|---|
| `RUN_PREFIX` | - | run name 前缀（如 `gsm8k`、`debug_dapo`） |
| `ROUTING_REPLAY_MODE` | `R3` | `R2` / `R3` / `disabled`，MoE router replay 模式 |
| `ENABLE_ROLLOUT_ROUTING_REPLAY` | `true` | rollout 阶段是否启用 routing replay |
| `MAX_PROMPT_LENGTH` / `MAX_RESPONSE_LENGTH` | 2048 / 4096 | 长度 |
| `TRAIN_BATCH_SIZE` / `PPO_MINI_BATCH_SIZE` | 256 | batch |
| `ACTOR_TP` / `ACTOR_EP` / `ACTOR_ETP` | 1/8/1 | actor 并行 |
| `ROLLOUT_TP` / `ROLLOUT_EP` | 8/8 | rollout 并行 |
| `TOTAL_TRAINING_STEPS` | 500 | 总步数（debug 时调小） |
| `LOAD_BALANCE_TYPE` | 空(OFF) | MoE aux loss 类型 |
| `OUTPUT_DIR` | 见上 | 覆盖日志输出根目录 |

完整变量清单和默认值见 `qwen3_30a3b_template.sh` 顶部的 `${VAR:-default}` 写法。
