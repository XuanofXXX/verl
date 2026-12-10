# TMax rollout 等待排查：模型看到了后台工具说明，启动服务仍超时

2026-12-02，任务 `psx1i2ukxru396rfe`，V1 `separate_async` + GRPO。最明确的个例是 Gunicorn：**模型输入里写明了后台启动方法，模型仍然用普通命令加 `&`。服务进程已经启动，这次工具调用却等了 180.17 秒才返回。** 这解释了一类可避免的等待。其他慢命令还包括安装依赖、下载和编译，不能用这个例子解释全部超时。

## Gunicorn 的 180 秒花在哪里

| 顺序 | 轨迹记录 |
|---|---|
| 模型收到的工具说明 | 第 5 步 `rollout_data/5.jsonl` 第 115 行的 `input` 中，`bash` 的描述明确要求长驻服务使用 `mode=start`，传前台命令并省略 `&`。前五步用于训练的 1,280 条输入均包含这段说明。 |
| 模型实际发出的调用 | 只传了 `command`，内容为 `cd /home/user/app && gunicorn --bind 127.0.0.1:8000 main:app &`。省略 `mode` 会进入默认的同步执行路径。 |
| 工具返回 | `commands.jsonl` 第 8 行记录耗时 180.17 秒、退出码 124、`timed_out=true`。 |
| 后续验证 | 第 9 行的 `ps` 用时 0.06 秒，仍能看到 Gunicorn 进程。第 13 行的接口检查用时 0.27 秒，成功返回。日志未记录服务首次就绪的时刻，也没有记录究竟是哪条文件描述符使调用保持打开。 |

可在共享盘核对[模型实际输入，第 115 行](../../output/1202_092930_tmax_a2r2_qwen35_35b_a3b_grpo_piDrifta2r2_tp2cp2ep8_pl8rl40_ut0.9_g32_psx1i2ukxru396rfe/rollout_data/5.jsonl)、[模型发出的工具调用](../../output/1202_092930_tmax_a2r2_qwen35_35b_a3b_grpo_piDrifta2r2_tp2cp2ep8_pl8rl40_ut0.9_g32_psx1i2ukxru396rfe/trials/5a25924df52f42e49207a6b8c434b803/trajectory.jsonl)和[连续命令结果，第 8–13 行](../../output/1202_092930_tmax_a2r2_qwen35_35b_a3b_grpo_piDrifta2r2_tp2cp2ep8_pl8rl40_ut0.9_g32_psx1i2ukxru396rfe/trials/5a25924df52f42e49207a6b8c434b803/commands.jsonl)。

这类调用可直接使用现有的 `bash` 工具参数：

```json
{"mode":"start","command":"cd /home/user/app && gunicorn --bind 127.0.0.1:8000 main:app"}
```

后台启动器分离标准输入、输出和错误流，返回 `task_id`。下一轮可以检查服务是否就绪，失败时按 `task_id` 查询日志。返回 ID 只表示启动器已接管进程，应用是否开始对外服务仍需检查。[工具定义](../../examples/tmax/tasks.py) · [后台启动实现](../../examples/tmax/background.sh)

## 这类等待如何拖慢训练

| 观察范围 | 实测 | 含义 |
|---|---|---|
| 前 5 个完整训练 step | 合计 403.5 分钟，`timing_s/gen` 占 316.6 分钟（78.5%），Actor 更新占 12.6%，重算 old log prob 占 7.2%。 | 此处 `gen` 计量 trainer 从 replay buffer 取到可训练样本所花的时间，不能当作 GPU 解码时长。 |
| 09:49–16:58，8 个 vLLM engine | 20,236 条采样，单 engine 的 `Running` 均值 1.56、P90 为 3，所有采样的 `Waiting` 均为 0。 | 该时段请求并发低，未见持续排队。日志不足以量化 GPU 计算单元利用率。 |
| TMax 并发 | 2 个 worker，每个 `max_concurrent=16`。按 trial 开始到完成的时间戳，前五步观察窗口内平均有 31.37 条轨迹在执行。 | 一条轨迹从创建沙箱前到清理结束都占一个槽。等命令返回时，它也无法向模型发送下一轮请求。 |
| 前 5 步实际训练的 1,280 条轨迹 | 45,248 次终端命令的中位耗时仅 0.065 秒。894 次被标记为超时，约占次数的 2.0%，却占命令累计耗时的 62.1%。 | 优先排查长尾。这里按并行轨迹累计命令时间，占比不能直接换算成训练墙钟时间。 |

另一个 trial 两次尝试安装 `openai-whisper`，各等约 180 秒；安装 `torchaudio fairseq` 又花了 143 秒，输出显示 GCC 正在编译。依赖安装与长驻服务需要分别归因。[依赖安装记录，第 11–17 行](../../output/1202_092930_tmax_a2r2_qwen35_35b_a3b_grpo_piDrifta2r2_tp2cp2ep8_pl8rl40_ut0.9_g32_psx1i2ukxru396rfe/trials/35db60a8807145e89036106a9ec6dca6/commands.jsonl) · [训练分项计时](../../output/1202_092930_tmax_a2r2_qwen35_35b_a3b_grpo_piDrifta2r2_tp2cp2ep8_pl8rl40_ut0.9_g32_psx1i2ukxru396rfe/log_rank0.log) · [vLLM 采样](../../output/1202_092930_tmax_a2r2_qwen35_35b_a3b_grpo_piDrifta2r2_tp2cp2ep8_pl8rl40_ut0.9_g32_psx1i2ukxru396rfe/rollout.log)

## 下一轮怎么验证

- **验证后台模式。** 用同一类服务启动任务，记录模型是否传了 `mode=start`，工具返回用了多久，以及后续就绪检查是否成功。这样能区分模型遵循程度、工具返回延迟与服务启动延迟。
- **单独验证并发。** 沙箱配额允许时，可保持模型、GPU 和 `rollout.n=32` 不变，单独提高每个 worker 的 `max_concurrent`。例如 16 调到 32，总上限从 32 条变为 64 条。主指标看**每小时可训练的完整 prompt 组数**，同时记录命令超时率、vLLM 的 `Running` 和 `Waiting`。现有数据支持先做这个对照；提高并发后的收益尚未实测。
- **保留现有组级异步。** 当前每个 prompt 采样 32 条，每次局部更新需要 2 个通过过滤的完整组。两组就绪即可开训，其他组可继续 rollout。任意 64 条散落在不同未完成组中的轨迹，尚不能触发这次更新。[整组完成逻辑](../../verl/trainer/ppo/v1/agent_loop_tq.py) · [训练取样与更新](../../verl/trainer/ppo/v1/trainer_base.py)
