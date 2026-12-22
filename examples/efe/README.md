# EFE MetaWorld+ on ME2B

这是 MetaWorld+ **privileged / code-as-policy** 的环境与训练接口 smoke。
LLM 通过 `bash` 编写、调试控制器，交付 `(T, 4)` 动作文件；独立沙箱从冻结状态回放，
用最后一步的 success 给出 0/1 reward。训练对象是 LLM 生成的代码和工具调用 token，
不是一个直接输出 80 Hz 连续动作的 VLA。

## 已验证的环境

- EFE 源码：`mll-lab-nu/embodied-first-exam`，commit
  `e0bbb7d5baf7dd9f868f9c336970ed0efb18c541`。
- 首个任务：`metaworldplus-reach-i00-privileged`，冻结 seed 0。
- 官方基础镜像：`ghcr.io/mll-lab-nu/efe:metaworld-0.1.0`，固定 digest
  `sha256:716487bc201923eac31a7359aed9b58c51e014a8fd4ae90533bc07dbf31b35cd`。
- ME2B 模板：`0fpz87v6ln4ohz39olik`，alias `efe-metaworld-0-1-0`；
  本次 build ID `ce553feb-a00c-4640-b01b-f87db2bd332f`，2 vCPU、5120 MB 内存。
- 沙箱 Python 3.11.13、MuJoCo 3.3.0、NumPy 1.26.4、Gymnasium 1.1.1，
  OSMesa 做 CPU 渲染；启动时检查 scripted policies 不存在、冻结状态 reset 哈希一致。
- 训练侧复用 `.venv`；SDK 在 `.venv-harbor` 子进程里运行，不混装依赖。

这是适配环境，`official_environment=false`：保留原始 `mw_tool.py`、`grade.py` 和冻结实例，
但没有启动 Harbor Compose 的 RCB monitor，也不声称复现官方进程数、磁盘写入量和计时审计。
agent 和 verifier 都通过 ME2B 禁用外网，比原任务 agent 的包仓库 allowlist 更严格。
评分只拷贝有大小限制的 `trajectory.npz`，不执行 agent 的 `gen.py`；grader/基础设施错误抛异常，
不伪装成训练的 0 分。两个沙箱在成功、失败或取消时都会尝试销毁，并记录结果。

## 网络与镜像

2026-11-16 实测：当前主机直连外部 GitHub/GHCR DNS 失败；训练模板中的代理
`http://10.217.142.63:8080` 可以访问 GitHub 和 GHCR。
在实际 `ubuntu_24` 公司沙箱内，此代理、已有沙箱代理 `http://10.229.18.27:8412`
以及 bashrc 的 `http://10.229.18.23:3128` 都通过了探测。
GHCR `/v2/` 返回 401 是正常的未认证 registry 响应，不是拉取失败。
ME2B 构建服务已经直接成功导入上面的官方镜像，本次无需改用第三方镜像内容。
详细矩阵在 `output/efe/network_sandbox.json`；不要把主机的 localhost 代理地址传入远程沙箱。

Git 下载需要时显式使用已测代理，例如：

```bash
git -c http.proxy=http://10.217.142.63:8080 clone --filter=blob:none --sparse \
  https://github.com/mll-lab-nu/embodied-first-exam.git data/efe/source
git -C data/efe/source -c http.proxy=http://10.217.142.63:8080 checkout \
  e0bbb7d5baf7dd9f868f9c336970ed0efb18c541
git -C data/efe/source -c http.proxy=http://10.217.142.63:8080 sparse-checkout set \
  images/metaworld embodied_first_exam/benchmarks/metaworldplus \
  tasks/metaworldplus/metaworldplus-reach-i00-privileged
```

当前已有模板可以直接复用。新部署或主动回收模板后，执行以下命令重建；凭据只从现有文件读取：

```bash
.venv-harbor/bin/python -m examples.efe.build_template
```

这一步在远程构建服务导入镜像，不需要本机 Docker。保留 `no_proxy` 中内部服务地址；
构建脚本和 worker 会追加 localhost、127.0.0.1、`.sankuai.com`，不会清空原值。

## 模板按批回收

MetaWorld+ privileged 的任务资产在启动时上传，50 个任务可以共用这个基础模板，
不需要每题创建一个模板。扩展到不同镜像或任务专属环境时，可以按环境分组分批周转：

1. 保留固定镜像 digest、构建配方、资源配置和输入文件哈希，按平台可用名额构建一批。
2. 构建 ready 后创建实例做运行验收，再评测这批任务的模型、checkpoint 和 seed。
3. 保存评分、轨迹、构建日志及清理状态，等待所有 agent/verifier 实例和重试结束。
4. 只删除本批次拥有、且没有实例继续使用的模板；查询模板列表确认删除生效。
5. 下一批或下次评测按同一配方 `skip_cache=False` 重建，再次做运行验收。

少量共享父模板可以常驻，批次子模板完成后回收。使用 `from_template(alias)` 的配方
仍依赖父模板存在；父模板也回收时，需要从固定镜像/配方重新建立依赖链。
缓存是加速手段，配方必须在缓存失效时也能完成构建，不能把缓存当作持久备份。

删除重建后 **template ID 会变化**。重新生成本次 `image_build.json`、agent config 和
数据映射；不能把旧报告中的 `status=success` 当作平台模板仍然存在的证明。
历史评测继续保留当时的 ID、build ID 和资产哈希，不覆盖成新 ID。

可用独立临时模板验证平台行为：

```bash
PYTHONPATH="$PWD:$PWD/benchmark" .venv-harbor/bin/python \
  -m harbor_me2b.probe_template_cache
```

此脚本构建、启动检查、删除，再同配方重建并检查，最后回收模板；不执行模型评测。
报告和每轮日志保存在 `output/efe/cache_probe/<run_id>/`，只操作它自己新建的唯一别名。
公司删除接口实测返回 HTTP 200，SDK 文档写的是 204；以删除后列表核验为准。
实测删除后立即重建能命中基础层与 RUN 层缓存，但未验证长期保留策略。
一次重建后的 30 秒启动检查曾超时，后续探测使用与 EFE 环境一致的 90 秒预算并保存
Python 启动、标记文件恢复和 MuJoCo 导入进度；构建成功不能替代运行验收。

2026-11-16 完整通过的探测 `f6b87cf90c9545e6a18edf7913c83dfa`：首次构建 27.455 秒
（基础层已有缓存），删除后重建 18.532 秒，FROM / USER / RUN 均命中缓存。
两次运行检查分别为 3.316 / 3.206 秒；两个模板均删除，模板总数从 214 恢复到 214。
这验证了短期删除重建与名额回收，不是冷构建测速或长期缓存承诺。
所有探测尝试的 sandbox/template 已回收；现有 EFE 基础模板保留。

生命周期探测与下方批量评测入口目前独立；自动构建、配额控制和模板回收尚未串联。

## 已有 vLLM 服务：批量纯评测

入口为 `examples.efe.evaluate`。默认跑完整 50 个 privileged 任务，使用各任务的默认冻结
实例。当前 checkout 已补齐这些任务；脚本会检查数量和资产，缺失时不把部分任务当作全套。
复用 `output/efe/prepared/manifest.json` 中的共享模板和 SDK 配置，每条评测结束后回收
agent/verifier 沙箱。它不启动模型、trainer，也不删除共享模板。

在仓库根目录运行，修改模型服务地址和本地模型目录：

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m examples.efe.evaluate \
  --base-url http://127.0.0.1:18080/v1 \
  --model-path /absolute/path/to/Qwen3.5-35B-A3B \
  --concurrency 2 \
  --output-dir output/efe/eval-qwen35
```

`--model-path` 只读取 tokenizer 和 HF config，必须匹配服务正在使用的模型；不在本进程
加载模型权重。`/v1/models` 只有一个模型时自动选择；多个模型时加
`--model <served-model-name>`。vLLM 若要求鉴权，在 `VLLM_API_KEY` 环境变量里设置，
或用 `--api-key-env <变量名>` 指定；不把凭据写入参数或结果。
API 请求直接连接给定地址，不读取主机 HTTP 代理。

常用附加参数（添加到同一命令）：

| 参数 | 行为 |
|---|---|
| `--task reach` | 只评 reach |
| `--task reach --task push --task pick-place` | 指定任务子集 |
| `--dry-run` | 校验任务与配置，不访问模型或创建沙箱 |
| `--resume` | 跳过已有结果，包括正常评分的 0 分；保留运行异常 |
| `--resume --retry-errors` | 仅重新运行异常项，不重跑正常评分的失败；旧 attempt 保留 |
| `--thinking` / `--no-thinking` | 原生模板的 `enable_thinking` 开关，默认关闭 |
| `--tool-format hermes` | 换用 Hermes 格式；默认 `qwen3_coder`，需与模型匹配 |
| `--sampling-seed 42` | 模型采样随机种子，不会修改物理场景 |

列出任务不需要模型路径：`.venv/bin/python -m examples.efe.evaluate --list-tasks`。
首次使用可先加 `--task reach`，全套评测使用新的 output-dir。相同 output-dir 只允许一个
进程写入；续跑会核对模型、预算、任务哈希、模板和构建记录，配置改变需要新目录。
服务端同名模型也应固定 checkpoint；客户端无法仅凭服务名证明服务端权重未变。

默认预算与已验证单条一致：16 轮、单次生成 4096 tokens、累计 response 16384 tokens
（包含工具上下文）、prompt 上限 8192 tokens、1800 秒 agent 时间、temperature=0。
对应开关为 `--max-turns`、`--max-tokens`、`--response-tokens`、`--prompt-tokens`、
`--episode-timeout`、`--temperature`。服务端上下文需容纳 prompt 与累计 response 预算。
使用 vLLM `/completions` 的 `return_token_ids` 和 `logprobs` 扩展；无需服务端
`--enable-auto-tool-choice`，工具调用由本地 parser 解析。尚未适配任意厂商的 chat API。

输出目录保存：

```text
run.json                          # 固定本次配置和任务清单
summary.json                      # 持续更新的总表和逐题结果
<task>/result.json                # 此题当前结果
<task>/attempts/<id>/result.json  # 不覆盖历史 attempt
<task>/attempts/<id>/agent_output.json
<task>/attempts/<id>/trials/...   # 工具交互、NPZ、评分日志、视频及清理状态
```

`success_rate` 只有全部选定任务正常评分完成时才给出；未完成时为 null，同时报告
`coverage`、`errors`、`pending` 和 `success_rate_graded`，避免只计算完成子集掩盖缺失任务。
全部正常评分的退出码为 0（任务得 0 分也是正常结果）；仍有异常项时退出码为 2。
SIGINT/SIGTERM 会等待已启动 rollout 清理沙箱，保留进度供续跑。
模式仍为 `official_environment=false`；不支持 standard 模式。

## 复现环境验收与单条 rollout

在仓库根目录执行：

```bash
.venv/bin/python -m examples.efe.prepare
OMP_NUM_THREADS=1 .venv/bin/python -m examples.efe.smoke qualify
```

`prepare` 生成 `output/efe/prepared/{agent_loop.yaml,smoke.parquet,manifest.json}`，
同时固定任务、共享工具与评分脚本的哈希。`qualify` 的三个独立 trial 是：空提交 0、
10 步零动作 0、46 步官方参考动作 1；后两者生成和评分沙箱的最终状态哈希相等。
参考动作仅用于环境验收，不进入模型 trial 或数据 prompt。

本次 Qwen3.5-35B-A3B 实测：10 次工具调用、11 轮模型回复，约 160.3 秒；模型自行编写
比例控制器，交付 35 步动作，独立 verifier success=1。模型生成 1421 tokens，工具上下文
4505 tokens，总 response 5926 tokens，logprob 和 mask 对齐。此时间不含首次模型加载/预热。

复用现有 vLLM 启动入口，并在启动前选择空闲 GPU。本次使用 Qwen3.5-35B-A3B、TP=2：

```bash
CUDA_VISIBLE_DEVICES=4,5 TENSOR_PARALLEL_SIZE=2 MAX_NUM_SEQS=4 OMP_NUM_THREADS=1 \
  LOG_DIR="$PWD/output/efe/model" bash benchmark/harbor_me2b/serve_qwen35.sh \
  --max-model-len 32768 --enforce-eager
```

在另一终端运行，`MODEL_PATH` 是上面服务实际使用的本地模型目录：

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m examples.efe.smoke rollout --model-path "$MODEL_PATH"
```

这里调用真实的 `EFEAgentLoop`，使用 Qwen 原生 tokenizer、`qwen3_coder` 工具格式和
`enable_thinking=false`，最多 16 轮、累计 response 16384 tokens。
HTTP `CompletionServer` 只用于独立 smoke；训练时使用 verl 原有的 server manager。
每个 trial 保存完整工具交互、最终 NPZ、原始评分日志及回放视频；汇总见
`output/efe/prepared/model_rollout.json`，训练输出见 `agent_output.json`。

## 接入当前 verl V1

`ppo_efe.yaml` 继承现有 Megatron / GRPO 配置并设置 `trainer.use_v1=true`。
在现有训练启动参数中替换这些项，模型、资源和并行配置沿用已验证的训练模板：

```text
--config-name ppo_efe
actor_rollout_ref.rollout.agent.default_agent_loop=efe
actor_rollout_ref.rollout.agent.agent_loop_config_path=/absolute/path/to/agent_loop.yaml
data.train_files=/absolute/path/to/qualified_train.parquet
data.val_files=/absolute/path/to/qualified_valid.parquet
```

也可通过 `EFE_AGENT_CONFIG` 指定 config 路径；远程训练必须让该文件和源码、SDK Python、
API key 文件路径对 rollout worker 可见。运行期覆盖放在 `efe.sandbox`，例如 log_dir，
会随主配置传给 Ray worker。单条 `smoke.parquet` 仅做数据接口调试，不当作训练和验证集。

数据流是：`agent_name=efe` → `EFEAgentLoop` → 持久 agent 沙箱 → 新 verifier 沙箱 →
`AgentLoopOutput.reward_score` → V1 `_agent_loop_postprocess` → TransferQueue 的 `rm_scores`。
工具观察的 loss mask/logprob 为 0；assistant token 的原始 logprob 保留。
reward 已给定时 V1 不再走额外 reward model。底层 terminal loop、取消清理和路由字段沿用 TMax。
本次没有启动优化器更新或远程 Hope 训练。

开始正式 GRPO 前要扩充并验收其他任务和 seed，按实例/任务划分独立训练与验证集。
Reach seed 0 太简单，同组全部成功会使 GRPO advantage 为 0；不能据此判断 RL 学习效果。
当前每个活动 rollout 评分时最多同时占两个 CPU 沙箱，配置默认每 worker 并发 2，
需要按照平台配额设置并发；批量吞吐和长期稳定性尚未测量。

验证命令：

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/experimental/agent_loop/test_efe_on_cpu.py \
  tests/experimental/agent_loop/test_tmax_on_cpu.py \
  tests/experimental/agent_loop/test_tmax_remote_on_cpu.py
```

EFE 测试覆盖独立评分、grader 错误、清理、共享源码哈希，以及 V1 实际
`_compute_score` / `_agent_loop_postprocess` 方法的 reward/mask 发布路径；测试替换外部
Ray/TransferQueue 服务，不等同于一次完整分布式训练。
