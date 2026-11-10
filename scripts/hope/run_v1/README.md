# 独立的多机 SSH 作业

本目录不依赖 `run_afo`。`run_v1.hope` 默认申请 open_training 队列的两个 worker，
每个 worker 8 张 80GB GPU，沿用本仓库的 CU13 镜像及 CPU/内存配置。
`run_interactive_worker.sh` 启动 SSH、反向隧道和空闲 GPU 负载管理器，不启动训练。
资源分配仍需经过 Hope 排队；提交成功不代表已经分配到 GPU。

## 提交

在当前开发机上操作：

```bash
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl
# 若尚未登录或登录已过期，先执行：
hope login xiachunxuan
bash scripts/hope/run_v1/submit.sh
```

可加 `-q open_training` 切换队列，`-n 3` 指定三个节点，
`--image IMAGE` 选择包含 sshd 的镜像。
队列需属于当前 hadoop-peisongpa-llm-dolphin 用户组。
默认使用 `hostname -I` 的第一个地址；多网卡机器可用 `--relay-host <本机可达IP>` 明确选择。

## 空闲 GPU 负载与实验自动切换

新版作业默认在每个 worker 的每张可见 GPU 上运行一个矩阵计算进程，目标占空比为 100%。
默认连续计算；实际 GPU 利用率取决于卡型和监控采样，并非保证固定为 100%。
每卡使用固定的约 192 MiB 张量缓冲区，另有 CUDA 上下文开销。

```bash
bash scripts/hope/run_v1/submit.sh -n 3                     # 默认目标 100%，连续计算
bash scripts/hope/run_v1/submit.sh -n 3 --idle-gpu-util 80  # 降低到 80% 目标占空比
bash scripts/hope/run_v1/submit.sh -n 3 --idle-gpu-util 0   # 关闭空闲负载
```

通过本目录的 `run.sh` 启动实验时，会在所有节点停止各卡负载，确认进程退出后才启动训练。
实验正常退出、报错或通过 `run.sh --stop` 停止后，先执行 Ray 清理，再释放本机占用，恢复空闲负载。
控制器在 worker 本地运行，开发机 SSH 中转断开不影响其调度。
实验包装进程被 SIGKILL 时，存活子进程会继续持有占用；另有 GPU 进程检查，
只要发现残留训练 GPU 进程就不会恢复负载。GPU 查询失败时也暂停负载，详情写入状态文件。
这意味着实验崩溃但残留进程未退出时，需要先清理残留，不能保证马上恢复。

手动登录 worker 启动实验时，必须通过作业目录里的 `experiment.sh` 包装实际命令：

```bash
# 在每台需要参与的 worker 内执行（connect.sh 已恢复 AFO_TASK_ID 等环境）：
bash /绝对路径/本次作业目录/experiment.sh bash /绝对路径/实验脚本.sh
```

上传或修改文件本身不会触发切换；实际执行 `run.sh` 或 `experiment.sh` 才会停止空闲负载。
直接启动 CUDA 命令无法保证负载提前退出，可能发生短暂争用。
自动切换不依赖实验脚本路径，也不会杀死不属于该控制器的 GPU 进程。
同一个 worker 同时只允许一个包装后的实验。

查看 `state/worker-N.idle.json` 中的 `phase`、`load_pids` 和 `error`，
运行日志为 `state/worker-N.idle.log`。控制器使用远端镜像的 `python3`/PyTorch 与 `nvidia-smi`；
控制器不可用时，实验入口会报错，不会带着尚未确认退出的空闲负载启动训练。
此功能需要用新版 `submit.sh` 创建作业，已运行的旧 worker 不会自动加载新增服务。

## 提交配置与端口

端口默认自动选择：从 24000 起寻找足够的连续空闲端口，跳过已有占机目录保留的端口，
并在输出中打印本次范围。排队、断线或更换中转机不会释放该作业的端口保留；
共享盘上的准备锁防止同时提交的作业选到相同端口。
需要固定端口时仍可指定 `--port-base 25000`，冲突时会报错。
确认作业已停止并清理其生成目录后，后续提交可重新使用这些端口。
`connect.sh` 和 `rebind.sh` 自动沿用已保存的范围，不需要手动填写端口。

提交器先生成独立目录 `output/interactive/<时间_UUID>/`，其中含实际的 `.hope`、
worker 脚本、`connect.sh`、密钥和状态文件；然后执行 `hope run ... --creator=xiachunxuan`。
这一步需要准备每次作业专用密钥，因此不要直接提交源码目录里的配置模板。
加 `--prepare-only` 可以只准备，不申请 GPU；随后可以进入打印出的目录手动执行
`hope run run_v1.hope --creator=xiachunxuan`。生成目录应保留至任务停止。

准备阶段会在当前账号 `~/.ssh/authorized_keys` 追加一条专用的受限隧道公钥，
不覆盖原有授权。它允许该任务的反向端口，不允许执行远程 shell。
密钥放在权限为 700 的作业目录内，通过共享盘供 worker 读取，不打包上传。
准备器使用本机 SSH 主机公钥校验中转机，并测试认证和反向转发，失败不会提交 GPU。
失败后若留有授权，可按生成目录的 `authorization.txt` 删除该次任务对应行。

## SSH 连接

当前开发机就是中转机。远端 worker 主动连到开发机的 22 端口，
把它们的 SSH 映射到开发机 `127.0.0.1:<PORT_BASE + worker编号>`，
其中 `PORT_BASE` 是提交时自动选定或明确指定的起始端口。
本机到自身 SSH 可达不代表 worker 到本机必然可达，首次启动仍需确认远程网络和镜像 sshd。

## 开发机更换后接管 SSH

新版 worker 从共享盘 `.secrets/relay.conf` 读取中转地址，每隔约 10 秒检查配置变化。
换到新开发机后，在同一账号、同一共享盘 checkout 中执行：

```bash
bash scripts/hope/run_v1/rebind.sh output/interactive/<原作业目录名>
# 多网卡时选择 worker 能访问的新开发机地址：
bash scripts/hope/run_v1/rebind.sh output/interactive/<原作业目录名> --relay-host <本机IP>
```

命令会复用该作业的隧道密钥，在新机器追加受限授权，保留已有 `authorized_keys` 内容；
检查全部反向端口、SSH 认证和转发后，原子发布新的 IP 与主机公钥版本。
始终严格校验主机公钥。worker 检测到配置变化后只重连隧道，保留自身 sshd，
不重新申请 GPU，不启动或停止实验，也不执行 `ray stop`。旧 SSH 会话会断开；
实验是否独立于会话继续运行取决于原来的启动方式，接管命令不保证会话中的前台进程存活。

命令默认等待 90 秒，并实际登录每个 worker 执行 `true`，全部成功才报告接管完成。
随后在新机器用原来的 `connect.sh 0` / `connect.sh 1` 登录，检查或操作原实验。
不要为了接管而执行 `run.sh`；它用于启动实验，会做 Ray 清理。
已经完成接管时重复执行不会重建健康隧道。

超时表示配置已发布但连接尚未全部确认，worker 会继续重试；查看
`state/worker-N.tunnel.log` 和状态文件中的 `relay`、`relay_generation`。
本机自检通过仍不能保证 worker 能访问新机器的 22 端口，可选择另一张可达网卡后重试。
端口被占用时命令会拒绝覆盖；不要停止不属于该作业的隧道。
旧中转机恢复后，可按 `authorization.txt` 的 marker 删除旧机上的该作业授权。

**兼容性：已经运行的旧版 worker 无法热升级。** 接管命令会拒绝没有动态配置支持的旧作业，
不会只修改磁盘脚本就声称已恢复。需要先通过旧中转机或平台终端恢复访问，
或在方便时用新版 `submit.sh` 创建下一份占机作业；新版作业之后可反复接管。

## 登录与多机实验

分配完成后，按 worker 数量打开终端，使用提交时打印的完整路径：

```bash
bash /绝对路径/本次作业目录/connect.sh 0
bash /绝对路径/本次作业目录/connect.sh 1
```

每个连接进入对应 worker。连接脚本自动恢复该 worker 的 `AFO_ENV_CLUSTER_SPEC`、
`AFO_APPID`、`AFO_TASK_ID`、GPU 可见性及 `VERL_OUTPUT_DIR`。
在各 worker 中分别切换到仓库，用实验包装入口运行同一实验脚本：

```bash
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl
bash /绝对路径/本次作业目录/experiment.sh bash scripts/hope/你的实验脚本.sh
```

沿用 `qwen3_30a3b_template.sh` 的脚本会从 `AFO_ENV_CLUSTER_SPEC` 解析 head、rank 和节点数。
所有 worker 都需要启动；不要在 SSH 终端再次执行提交命令。
自定义 torchrun 脚本需自行设置所有节点相同的 rendezvous 地址和不同的 node rank。
训练通信直接走 worker 间网络，反向 SSH 隧道只负责登录。
SSH 断开不保证训练继续，长实验可在 worker 内使用 tmux（镜像需提供）。

## 状态与结束

`state/worker-N.status` 表示启动阶段；`tunnel_running` 只表示 sshd 与隧道进程存活，
不是 GPU 健康或训练成功检查。具体错误见对应 `.sshd.log` 和 `.tunnel.log`。
镜像没有 sshd 或 sshd 启动失败会让 worker 退出；隧道断开会每隔 10 秒重试。

退出 SSH、结束训练不会释放这份 Hope 作业的 GPU。使用 Hope 平台停止对应作业后，
按 `authorization.txt` 移除这次授权，再删除生成目录及密钥。不要删除其他任务的授权。

## 本机一条命令启动多机实验

机器分配好、所有 worker 的隧道就绪后，在仓库根目录运行：

```bash
bash scripts/hope/run_v1/run.sh scripts/hope/你的实验脚本.sh
```

启动器自动选择唯一一份状态新鲜的作业，通过短暂的 SSH 控制连接在每个 worker 上准备独立进程。
所有 worker 准备完成后才开始实验；启动阶段失败则取消本轮。
远端进程独立于 SSH 会话，标准输入关闭，日志写到共享盘。
本机 tmux 按照申请的 worker 数量建立 pane，只读取各节点日志。
实验位于 index 0；自动创建 index 1 的 `nvitop` 监控窗口，采用与 index 0 相同的分屏布局，
两个窗口的 pane 编号都对应 worker 编号。每个监控 pane 在对应 worker 上激活
`/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl/.venv/bin/activate`
后运行该环境的 `nvitop`，显示显存和 GPU 利用率，不会触发实验的空闲负载切换。
按 `Ctrl+B` 后按 `1` 查看监控，按 `0` 回到实验；pane 太小时可按 `Ctrl+B` 后按 `z` 放大。
监控窗口会在实验结束后继续显示，下一轮启动会一并重建，不会阻止重跑。
它会打印 `tmux attach -t afo-...` 命令；复制执行即可查看。
使用 `Ctrl+B` 后按左右方向键切换 pane。`Ctrl+C`、关闭 tmux、SSH 断开或中转机更换
都只影响查看，不停止实验。停止实验必须执行下方的 `--stop` 命令。
任一节点结束后会通知其余节点停止，退出时执行 `ray stop -f`，不会停止 Hope 作业。

所有节点确认完成清理后，直接再次执行 `run.sh` 即可跑下一轮。
是否允许重跑取决于远端完成记录，不取决于 tmux 是否存在或心跳是否超时。
状态过期且没有完成记录时会拒绝覆盖，避免旧实验仍在运行时被误杀。

当前启动顺序针对 `qwen3_30a3b_template.sh` 系列：先暂停所有节点的空闲负载、清理 Ray 和旧时间戳，
启动 head，看到 `Ray head node started` 后才启动 worker。其他自定义脚本需遵循同一就绪信号，
否则等待十分钟后退出。每次启动的 head 日志保存在作业目录 `runs/<UUID>/head.log`，
各节点完整日志为 `worker-N.log`，状态为 `worker-N.json`，清理完成记录为 `exit-N.json`。
脚本后面的参数会原样传给各节点；本机未显式传入的环境变量不会自动传到远端。

若同时有多份作业，可以明确指定（路径来自 submit.sh 输出）：

```bash
bash scripts/hope/run_v1/run.sh \
  --allocation output/interactive/20261022_184728_dbe6e96e \
  scripts/hope/你的实验脚本.sh
```

目录存在不代表机器已分配或仍在运行；启动器会检查所有节点最近的隧道状态。

查看状态、重新打开窗口或停止当前实验：

```bash
allocation=output/interactive/<作业目录名>
bash scripts/hope/run_v1/run.sh --allocation "$allocation" --status
bash scripts/hope/run_v1/run.sh --allocation "$allocation" --attach
bash scripts/hope/run_v1/run.sh --allocation "$allocation" --stop
```

`--attach` 重建日志与 nvitop 窗口，不启动第二份实验。
`--stop` 通过共享盘发送停止请求，即使 SSH 不通也可提交；远端收到后清理 Ray，
用 `--status` 确认所有节点的退出结果。该命令不会结束 Hope 占机作业。
共享盘或 worker 本身不可用时无法保证立即执行停止请求。
新行为适用于更新后通过 `run.sh` 启动的实验，旧实验无法原地转换为独立进程。
手动通过 `connect.sh`/`experiment.sh` 启动的前台命令仍受 SSH 断开影响。
作业配置已命名为 `run_v1.hope`；已有的 `output/interactive/` 分配目录保持兼容。

`--allocation PATH` 可放在实验脚本之前或之后；用 `--` 分隔的后续参数只传给实验脚本。
