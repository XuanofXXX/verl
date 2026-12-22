# ALFWorld 训练中的 ScienceWorld 定期验证

训练仍使用 ALFWorld；在 V1 trainer 的 `TEST_FREQ` 验证点，用当前 rollout 模型同时评测
ALFWorld seen/unseen 和 ScienceWorld。ScienceWorld 的场景、动作执行和评分由独立
CPU HTTP 服务提供，不需要额外的模型 GPU。验证会增加该训练步的耗时。

接入使用 [AgentGym 的 ScienceWorld 服务](https://github.com/WooooDyy/AgentGym/tree/3ef9235d23e68e7c2920c5422ad957dc8ced5c6c/agentenv-sciworld)
和 [AgentEval 的 sciworld_test.json](https://huggingface.co/datasets/AgentGym/AgentEval/tree/main)。
提示词采用与本仓库 ALFWorld 一致的单动作输出格式，每条轨迹最多 100 次动作，每次
最多 128 tokens；还受训练配置中的总 response token 预算限制（包含中间观察）。
这是固定任务集上的跨环境验证；提示词和预算不同于 AgentGym 官方 ReAct 评测，
结果不能直接作为官方榜单协议下的成绩。预处理不读取或暴露任务解答。

## 1. 启动 CPU 环境服务

在一台训练 rollout 节点能访问的内网机器上运行。可以使用已有 CPU 机器，或训练
节点的 CPU。服务需要一直存活至训练结束。下列命令从仓库根目录执行：

```bash
# ScienceWorld 需要 Java 8+；服务机器须已有可用 Java。
java -version

# 服务单独使用 Python 环境；不要覆盖训练已有的 .venv。
# 仅首次创建；以后直接复用该目录。
uv venv --python 3.12 /absolute/path/to/scienceworld-venv
uv pip install --python /absolute/path/to/scienceworld-venv/bin/python \
  -r examples/scienceworld/requirements-server.txt

SCIWORLD_PYTHON=/absolute/path/to/scienceworld-venv/bin/python \
SCIWORLD_PORT=36001 bash examples/scienceworld/serve.sh
```

安装沿用现有 `UV_INDEX_URL` 和代理配置。ScienceWorld 固定为内网包源可用的 1.2.2，AgentGym 固定
到 requirements 中的 commit，避免升级导致任务 ID 映射变化。服务只开一个 uvicorn
worker，因为环境 ID 和 JVM 句柄保存在服务进程内；不要增加 `--workers` 或使用
不保持会话的负载均衡。服务无鉴权，只提供内网访问。
启动入口使用 Python 隔离模式，避免集群默认 `PYTHONPATH` 中 Spark 的旧 Py4J
覆盖服务环境的版本，导致找不到 Java bridge JAR。
若服务机器不能直接访问 GitHub，可先在可访问的机器取得同一 commit 的 AgentGym
源码，再传到服务机器，使用下面命令替代 requirements 安装：

```bash
uv pip install --python /absolute/path/to/scienceworld-venv/bin/python \
  'scienceworld==1.2.2' /absolute/path/to/AgentGym/agentenv-sciworld
```

`serve.sh` 默认监听 `0.0.0.0:36001`，可用 `SCIWORLD_HOST` 修改绑定地址。
下文的 `http://CPU_HOST:36001` 必须替换成所有 rollout 节点可访问的实际内网地址；
多机训练不能填 `localhost` 或 `0.0.0.0`。
HTTP 客户端不使用代理，避免内部环境请求被转发到外部代理。

## 2. 生成验证数据

在仓库根目录，使用训练环境准备数据；服务须先启动。

```bash
# 如需 Hugging Face mirror，在下载前设置 HF_ENDPOINT=https://hf-mirror.com。
.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download(
    repo_id="AgentGym/AgentEval", repo_type="dataset",
    filename="sciworld_test.json", local_dir="data/scienceworld/raw",
))
PY

.venv/bin/python -m examples.scienceworld.prepare_data \
  --input data/scienceworld/raw/sciworld_test.json \
  --env-server-base http://CPU_HOST:36001 \
  --output data/scienceworld/agent_eval.parquet
```

预处理会依次 reset 各任务，保存初始观察、服务地址及任务名称/variation，并生成
`agent_eval.manifest.json`，记录输入文件 SHA256 和任务映射。训练验证会核对任务映射，
避免更换模拟器后静默测到不同任务。改变服务地址或版本后，生成新的 Parquet；
程序拒绝覆盖已有 Parquet。数据文件须在训练节点共享可见。

## 3. 启用训练中的定期验证

现有 ALFWorld 的 `agent_loop.yaml` 已注册 ScienceWorld，Parquet 中的 `agent_name`
会自动选择对应环境。已有训练脚本不需要改格式。在已分配好 GPU 的训练环境中，
例如使用现有 V1 TIS 脚本：

```bash
export VERL_DIR="$PWD"
export TEST_DATA_PATH="${VERL_DIR}/data/alfworld/valid_seen.parquet,${VERL_DIR}/data/alfworld/valid_unseen.parquet,${VERL_DIR}/data/scienceworld/agent_eval.parquet"
export TEST_FREQ=15
bash scripts/hope/alfworld/ling3_grpo_alfworld_tis.sh \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  trainer.validation_pass_at_ks='[1]'
```

上面命令会真正启动训练，示例不是本地 CPU 检查命令。其他使用 V1
`ppo_alfworld_trainer.yaml` 的脚本也可以添加相同配置。提交平台任务时，需把这些配置
放进实际提交的实验脚本；不要依赖本地 export 自动传到远程机器。
该接入验证的是 V1 路径，`fully_async_main` 的独立 trainer 不在此示例的覆盖范围。

`TEST_FREQ=15` 表示每 15 个训练 step 验证一次；默认启动前不验证。
如需在第 0 步验证，可另加 `trainer.val_before_train=true`。`val_kwargs.n=1` 表示
每个任务运行一次，不影响训练的 GRPO `ROLLOUT_N`。验证使用独立 `val` 分区，
ScienceWorld 数据不进入 ALFWorld 的训练集。

日志按数据源分开：

| 指标 | 含义 |
| --- | --- |
| `val-core/scienceworld/agent_eval/acc/mean@1` | 完成率，只有环境得分 100 才算成功 |
| `val-aux/scienceworld/agent_eval/reward/mean@1` | 平均部分得分，缩放到 0–1，负失败分归零 |
| `val-aux/scienceworld/agent_eval/scienceworld_score/mean@1` | 模拟器原始得分的均值 |
| `val-aux/scienceworld/agent_eval/steps/mean@1` | 模型执行动作次数的均值 |

ALFWorld 的 seen/unseen 指标照常输出。服务或模型异常会使验证失败并报错，
不会计成普通任务失败；动作请求不会自动重试，以免重复执行动作。
轨迹完成或异常退出时会关闭远程环境。服务掉线或网络超时可能需要重启服务清理
残留 JVM；重新开始验证时重新创建环境。

默认每个 Ray rollout worker 同时最多保有 2 个 ScienceWorld 环境（每个环境一个 JVM），
限制配置在 `examples/alfworld/agent_loop.yaml`。总并发随 worker 数量增加，需按 CPU
和内存容量调整。增加模型 rollout 并发不会绕过这个环境并发限制。

## 本地 CPU 检查

```bash
bash -n examples/scienceworld/serve.sh
.venv/bin/python -m pytest \
  tests/experimental/agent_loop/test_scienceworld_on_cpu.py \
  tests/trainer/ppo/v1/test_scienceworld_validation_on_cpu.py \
  tests/experimental/agent_loop/test_alfworld_on_cpu.py -q
```

单元测试使用模拟 HTTP/模型，覆盖环境清理、任务映射、部分得分、token mask，以及
V1 agent 分发、TransferQueue 写入和验证指标。它们不代表完成了多机 GPU 训练验证。
