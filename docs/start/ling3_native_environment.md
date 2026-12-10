# Ling-3.0-tiny / Megatron Bridge 环境配置记录

记录日期：2026-10-30。目标是在现有 `verl/.venv` 中保留 Torch 2.13 和 vLLM 0.29，修复 TE、FlashAttention、FlashInfer 的兼容性问题，使 Ling 的 Megatron Bridge + V1 训练路径能够运行。

本文记录本机实际完成的安装和验证。恢复命令依赖已经准备好的共享盘产物，**不是从空目录创建环境的一键安装教程**。本次没有重新安装 Torch/vLLM，也没有替换系统 GLIBC。

## 1. 环境与目录

| 组件 | 本次使用版本 / 配置 |
| --- | --- |
| Python | 3.12.13，使用现有 `.venv` |
| PyTorch | `2.13.0+cu130` |
| vLLM | `0.29.0` |
| Megatron Core / Bridge | `0.19.2` / `0.6.2` |
| Transformers | `5.12.1` |
| Transformer Engine | `2.16.1`，本机源码编译 |
| FlashAttention | `2.8.3`，cu130 / torch2.13 wheel |
| FlashInfer Python / cubin | `0.6.18` / `0.6.18` |
| FLA | `0.5.2` |
| NumPy / Numba | `2.3.5` / `0.65.0` |
| 编译工具 | CUDA Toolkit 13.0、GCC 12.2.1、CMake |
| 系统 GLIBC | `2.34` |
| 实测 GPU | A100-SXM4-80GB；四卡训练使用其中四张 |

后续命令在同一个 Bash 会话中执行，先定义路径：

```bash
export VERL_SHARED_ROOT=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan
export VERL_REPO="${VERL_SHARED_ROOT}/code/verl"
export VERL_STACK="${VERL_SHARED_ROOT}/code/native-wheels/torch2.13-cu130"
export VERL_PYTHON="${VERL_REPO}/.venv/bin/python"
cd "${VERL_REPO}"
source "${VERL_STACK}/env.sh"
command -v python
"${VERL_PYTHON}" -c 'import sys, torch; print(sys.executable); print(torch.__version__)'
```

依赖、构建产物和下载缓存保留在 `xiachunxuan` 下；运行时编译缓存默认使用 `verl/.cache/runtime` 下的进程独立目录。系统 CUDA、GCC、CMake 和 GLIBC 继续复用。

| 相对 `VERL_SHARED_ROOT` 的路径 | 用途 |
| --- | --- |
| `code/verl/.venv` | 唯一使用的训练 Python 环境；不要与 `venv` 或 Conda 混用 |
| `python/bin/uv` | 安装依赖使用的 uv |
| `python/cpython-3.12.13-linux-x86_64-gnu` | `.venv` 使用的基础解释器及 C++ 运行库 |
| `code/TransformerEngine` | 原始 TE 仓库，保留原状 |
| `code/flash-attention` | 已检查的本地 FA 仓库，本次无需重编译 |
| `tmp/native-build-20261030/TransformerEngine` | TE v2.16.1 构建源码，包含匹配的子模块 |
| `code/native-wheels/torch2.13-cu130` | wheel、恢复脚本、构建脚本、安装快照和原生库测试日志 |
| `python/native-packages/flashinfer-cubin-0.6.18` | FlashInfer cubin 的永久文件目录 |
| `.cache` | uv 包、Torch 下载、HF 下载等持久缓存；运行时编译缓存使用 `code/verl/.cache/runtime` |
| `code/verl/models/inclusionAI/Ling-3.0-tiny` | 本地模型 |

## 2. 使用已有产物恢复环境

适用前提：现有 `.venv` 仍是 Python 3.12 / Torch `2.13.0+cu130`，已有 vLLM、Megatron、FLA 等依赖；共享盘上的 TE wheel、FlashInfer 永久目录和预备 uv 缓存均保留。

先查看 GPU 占用，再选择一张空闲卡。恢复脚本末尾会执行 CUDA 验证，因此不只是安装文件。

```bash
nvidia-smi

# 示例用 4 号卡；仅在确认该卡空闲后执行，或改成实际空闲卡编号。
export CUDA_VISIBLE_DEVICES=4
bash "${VERL_STACK}/reinstall.sh"
```

脚本会按顺序：

1. 安装共享缓存的 Python 启动钩子；基础解释器缺少 `libstdc++.so.6` 时，补入保存的 GCC 12 运行库。
2. 检查 Python 和 Torch 版本，卸载旧的 TE 拆分包。
3. 安装本地编译的 TE wheel，以及对应 Torch 2.13 的 FlashAttention wheel。
4. 固定 NumPy 为 2.3.5，恢复 FlashInfer cubin 0.6.18 并固定其永久目录链接。
5. 执行 `verify_native_stack.py`，检查真实 CUDA 运算和 vLLM 原生扩展。

网络安装沿用当前任务可达的代理，保留 `no_proxy` / `NO_PROXY` 中的 localhost、回环及集群地址。脚本仅为指定包选择索引，不全局修改正常的 `UV_INDEX_URL`。`HF_ENDPOINT` 与 Python 包索引相互独立；使用现有本地模型时不需要下载 Hugging Face 权重。

**恢复脚本的边界：** FlashAttention 和 NumPy 步骤可能需要联网；FlashInfer 步骤依赖已准备的共享 uv 缓存，使用离线安装。脚本不会补齐一个空环境，也不会主动替换已经存在但版本错误的 `libstdc++.so.6`。若迁移到新机器，需要同时准备工具链、基础环境、源码子模块和这些共享产物。

## 3. TE：同时解决 Torch ABI 和 GLIBC 要求

原来的 TE 扩展与升级后的 Torch 不匹配。另一个候选 TE 2.16.1 预编译 wheel 虽然匹配 cu130 / torch2.13，却要求 GLIBC 2.38 和 GLIBCXX 3.4.32；本机 GLIBC 是 2.34，不能直接使用。

最终从本地 TE 仓库的 `v2.16.1` tag 导出独立源码，并配齐该 tag 对应的子模块，在本机编译。没有修改原始 TE checkout。

### 3.1 重编译

已有构建源码和工具链时，执行：

```bash
bash "${VERL_STACK}/build_te.sh"
```

脚本中的关键设置如下：

| 设置 | 值与原因 |
| --- | --- |
| Python / Torch | 使用现有 `.venv`，`uv build --no-build-isolation`，避免隔离构建引入另一版 Torch |
| `CUDA_HOME` | `/usr/local/cuda-13.0` |
| `CC` / `CXX` | `/opt/mtos/gcc-toolset-12/root/usr/bin/gcc` / `g++` |
| CMake | `/usr/local/cmake/bin` 加入 PATH |
| `CUDNN_PATH` | `.venv/lib/python3.12/site-packages/nvidia/cudnn` |
| `CPATH` | 加入 `${CUDNN_PATH}/include`，解决 PyTorch 扩展编译找不到 `cudnn.h` |
| `NVTE_FRAMEWORK` | `pytorch` |
| `NVTE_CUDA_ARCHS` | `80;90`；实际 GPU 验证只覆盖 SM80 |
| `NVTE_NO_LOCAL_VERSION` | `1` |
| 编译并行度 | `MAX_JOBS=16`、`NVTE_BUILD_MAX_JOBS=16`、`NVTE_BUILD_THREADS_PER_JOB=1` |
| `TMPDIR` | `${VERL_SHARED_ROOT}/tmp` |

本次补充的构建依赖包括 `wheel==0.48.0`。构建使用的子模块提交为：

```text
cudnn-frontend  97f6cb3b88cacff507cca1280db5650a457d92b3
cutlass         57e3cfb47a2d9e0d46eb6335c3dc411498efa198
googletest      f8d7d77c06936315286eb55f8de22cd23c188571
```

生成的文件是 `${VERL_STACK}/transformer_engine-2.16.1-cp312-cp312-linux_x86_64.whl`，同时包含 TE core 和 PyTorch 扩展。安装时移除旧的 `transformer-engine-torch`、`transformer-engine-cu12` / `cu13` 拆分包，避免混装；具体命令已保存在 `reinstall.sh`。

### 3.2 C++ 运行库

本机编译后，TE core 检出的最高所需符号版本为 GLIBC 2.34、GLIBCXX 3.4.29。系统 GLIBC 已满足要求，但 Python 实际加载的 C++ 运行库也必须提供对应符号。

本次将 GCC 12 的 `libstdc++.so.6.0.30` 保存到 `${VERL_STACK}`，并复制为共享基础解释器 `lib/libstdc++.so.6`，通过解释器已有的 RPATH 加载；`.venv/lib/libstdc++.so.6` 链接也指向该副本。最终运行不依赖 home 目录库、私有 GLIBC loader、`LD_PRELOAD` 或临时覆盖目录。

TE 只构建了 PyTorch 后端。若因环境中存在 JAX 而出现缺少可选 JAX 扩展的提示，不代表本次 PyTorch 后端安装失败；以 CUDA 前后向验证结果为准。

## 4. FlashAttention、FlashInfer 和 NumPy

### 4.1 FlashAttention：版本号相同，Torch ABI 也可能不同

旧的 FA 2.8.3 wheel 是针对 Torch 2.10 构建的。此次仍使用 FA 2.8.3，但换成 verl 的 cu130 / torch2.13 wheel，因此无需编译本地 FA 仓库。

对应安装命令，已包含在恢复脚本中：

```bash
uv --no-config pip install --python "${VERL_PYTHON}" \
  --no-deps --reinstall-package flash-attn \
  --default-index https://verl-project.github.io/verl-wheelhouse/cu130/torch2.13/simple/ \
  'flash-attn==2.8.3'
```

本次验证的是 FlashAttention-2，不包含可选的 FlashAttention-4 路径。

### 4.2 FlashInfer：Python 与 cubin 必须一致

原来 Python 包是 0.6.18，而 cubin 是 0.6.12。最终两者均为 0.6.18，版本检查保持开启，没有设置 `FLASHINFER_DISABLE_VERSION_CHECK` 绕过错误。

安装当时，所需 cubin 从官方索引 `https://flashinfer.ai/whl/flashinfer-cubin/` 获取。wheel 约 1.5 GiB，展开约 6.14 GiB、85,498 个文件。DolphinFS 上遇到两个实际问题：跨目录 hardlink 被拒绝；copy 安装时逐文件 rename 间歇出现 `Device or resource busy (os error 16)`。

最终采用以下流程：

1. 将校验过的完整 wheel 内容保存到 `${VERL_SHARED_ROOT}/python/native-packages/flashinfer-cubin-0.6.18`。
2. 准备共享 uv 缓存，用 `--link-mode symlink` 离线安装包及元数据。
3. 执行 `pin_flashinfer_payload.py`，将包链接直接指向永久目录，并将元数据落为本地文件。

已有预备缓存时，可单独恢复：

```bash
UV_CONCURRENT_INSTALLS=1 RAYON_NUM_THREADS=1 \
uv --no-config pip install --python "${VERL_PYTHON}" \
  --no-deps --offline --link-mode symlink \
  --default-index https://flashinfer.ai/whl 'flashinfer-cubin==0.6.18'
"${VERL_PYTHON}" "${VERL_STACK}/pin_flashinfer_payload.py"
```

永久目录是运行依赖，不能删除。固定链接后，运行不依赖 uv 缓存；但上述离线复装仍依赖 `.cache/uv`。若缓存丢失，需要重新下载并准备安装缓存，不能仅凭永久目录直接重跑这条离线命令。该步骤也不负责安装缺失的 `flashinfer-python`。

### 4.3 NumPy：显式固定，并避开项目 override

NumPy 2.5.3 与本环境的 Numba 0.65.0、mistral-common 不兼容，降到 2.3.5 后相关导入通过。

```bash
uv --no-config pip install --python "${VERL_PYTHON}" \
  --no-deps --link-mode copy --default-index https://pypi.org/simple \
  'numpy==2.3.5'
```

这里的 `--no-config` 有实际作用：当前项目的 uv `override-dependencies` 含 `numpy>=2.0.0`；不禁用项目配置时，曾出现命令请求 2.3.5、实际仍保留 2.5.3 的情况。安装后应检查实际版本，而不只看命令是否成功退出。

## 5. 共享缓存与多进程编译

本 checkout 的 `.venv` 默认将 Triton 编译产物和启用落盘的 autotune 结果写到仓库根目录的 `.cache/triton/`。路径与启动目录、PID、节点名无关。新 Python 进程自动生效，已运行的 worker 保持原设置。Git 和 Ray 打包均排除 `.cache/`。

原生环境通过 `00_verl_shared_cache_defaults.pth` 加载 `_verl_shared_cache_defaults.py`。仓库的 `00_verl_persistent_triton.pth` 排在它前面，先保存调用方的目录，再执行原钩子并单独设置 Triton。原生恢复脚本只安装原钩子。新建、移动或重建虚拟环境后，在仓库根目录执行以下命令安装和验证附加钩子。

```bash
bash scripts/hope/runtime_cache/install.sh
.venv/bin/python -B scripts/hope/runtime_cache/verify_triton_cache.py
.venv/bin/python -c 'import triton; print(triton.knobs.cache.dir, triton.knobs.cache.manager_class)'
```

- 显式设置的 `TRITON_CACHE_DIR` 和 `TRITON_CACHE_MANAGER` 优先。原生 `env.sh`、旧 worker 和 ALFWorld 自动生成的临时目录会被识别并切换到仓库默认值。诊断脚本自选目录仍可隔离。旧脚本里的 `VERL_ISOLATE_TRITON_CACHE` 不控制这个钩子。以 worker 进程内实际路径为准，vLLM 的编译后端仍可能在启动后重定向到自己的目录。
- DolphinFS 曾在多进程替换同一文件时出现 FileNotFoundError。默认目录使用[共享文件写入实现](../../scripts/hope/runtime_cache/_verl_triton_files.py)，写完临时文件并关闭后用硬链接发布，已存在的文件保持不变。并发冷启动仍可能重复编译。更换文件系统需确认支持硬链接。只与可信进程共享可执行编译缓存。若缓存损坏或需要强制重新调优，可显式选择空目录。不要在运行中清理或直接搬移缓存，部分索引含绝对路径。
- uv、Torch、Hugging Face 下载路径保持共享。TorchInductor 曾在共享读取 .kernel_perf 时失败，继续沿用原生隔离。XDG、Torch extensions、FlashInfer、TileLang、CUDA、vLLM、Numba 同样沿用原钩子。当前安装版在 /tmp 按进程建目录，外部恢复源使用仓库 .cache/runtime。设置 VERL_SKIP_RUNTIME_CACHE_ISOLATION=1 会跳过原钩子的这部分隔离。
- 如需恢复原生行为，移走本 checkout 的 `.venv/lib/python3.12/site-packages/00_verl_persistent_triton.pth`，从未继承自定义管理器的 shell 重启。无需删除缓存。实测见 [A100 缓存验证](../reports/fla-a100-1204/README.md)。

本地 Ray 的 IPC 临时目录使用短路径 `/tmp/ling3-ray-<uid>-<pid>`，避免共享盘长路径超出 Unix socket 路径限制。

## 6. 分层验证安装是否有效

先选择一张空闲 GPU 并设置 `CUDA_VISIBLE_DEVICES`，从仓库根目录依次执行：

```bash
cd "${VERL_REPO}"
"${VERL_PYTHON}" "${VERL_STACK}/verify_native_stack.py"
"${VERL_PYTHON}" -m pytest -q tests/models/test_ling3_attention_on_cpu.py -k cuda_kernel
"${VERL_PYTHON}" -m pytest -q tests/models/test_ling3_bridge_on_gpu.py
bash scripts/hope/math/ling3_grpo.sh --check
```

本次结果：

| 检查 | 已通过的内容 |
| --- | --- |
| 原生依赖 smoke | TE fused RMSNorm + Linear CUDA 前后向；FA / FlashInfer 与 Torch SDPA 对比；vLLM 原生扩展导入与 Ling 架构注册 |
| Ling attention | 2 个真实 CUDA kernel 测试通过 |
| Bridge + V1 | 1 个 GPU 集成测试通过，包含小模型权重双向转换、V1 packed 前向和反向 |
| 真实 checkpoint | 32 个 shard、9,283 个 tensor 的名称 / 形状及双向 Bridge 映射通过 |

vLLM 0.29 的相关扩展名是 `vllm._C_stable_libtorch` 和 `vllm._moe_C_stable_libtorch`；不要仅凭旧名称 `vllm._C` 无法导入判断安装失败。

## 7. 本机四卡短测

本地测试使用专门入口 `tools/ling3_local_smoke.sh`。共享 Hope 模板包含面向整机的 Ray 清理操作，不应拿它在仍有其他任务的本机直接启动。

```bash
cd "${VERL_REPO}"
nvidia-smi

# 以下是本次使用的编号；复跑前应确认这四张卡均空闲。
# pipefail 保留训练失败的退出状态，tee 将日志写入共享盘。
set -o pipefail
CUDA_VISIBLE_DEVICES=4,5,6,7 bash tools/ling3_local_smoke.sh \
  2>&1 | tee "${VERL_SHARED_ROOT}/tmp/ling3-local-smoke-$(date +%Y%m%d-%H%M%S).log"
```

此入口启动独立 Ray，只使用指定的四张 GPU。配置为真实完整 Ling checkpoint、2 张 actor 卡（EP=2）、2 张 rollout 卡（每个副本 TP=1）、V1 `separate_async`、2 步、batch 4、rollout n=2、prompt/response 上限 256/64。

短测中解决了以下问题，配置已写入脚本：

- V1 即使关闭验证，也会初始化验证数据集，因此仍提供非空验证数据。
- 未安装 Apex 的梯度累积扩展，设置 `gradient_accumulation_fusion=false`。
- 两张 actor 卡使用 FP32 Adam moments 时，在首次分配优化器状态时 OOM。短测启用 precision-aware optimizer，将 `exp_avg`、`exp_avg_sq` 设为 BF16，主梯度仍为 FP32。默认八卡 actor 的正式脚本没有因此改用 BF16 moments。
- 启用上一节的每进程 Triton 缓存，处理并发编译问题。

最终退出码为 0，完成 2/2 步，实际经过 vLLM 生成、log-prob 重算、反向、优化器步骤和 actor 到 vLLM 的 NCCL 权重同步。第二步耗时约 14.84 秒，峰值 PyTorch allocated memory 约 47.93 GiB；该数值不是整机 NVML 显存总占用。第一步包含编译，耗时约 207.44 秒。

**验证范围：** 所有回复都达到 64-token 上限且得到相同 reward=-1，因此 GRPO advantage、loss 和梯度为零。这证明执行链路跑通，不能据此声称策略已经学到东西。另一个独立 TE 优化器测试使用非零梯度，验证了 BF16 moments 配置下参数确实变化。

## 8. ALFWorld 入口与验证范围

已补充 `scripts/hope/alfworld/ling3_grpo_alfworld.sh`，默认一个八卡 EP=8 actor 节点和一个八卡 TP=1 rollout 节点，使用 `ppo_alfworld_trainer.yaml` 和 TextWorld agent，关闭 thinking 与 routing replay。

已完成 ALFWorld 环境、Ling 多轮 token / mask / log-prob 和 Hydra 配置验证，脚本与 ALFWorld CPU 测试合计 21 项通过。完整 ALFWorld GPU 训练及多节点 EP=8 仍未验证。

以下命令是集群提交入口，**会提交训练任务**，不是环境检查命令：

```bash
cd "${VERL_REPO}"
bash scripts/hope/run.sh alfworld/ling3_grpo_alfworld.sh 2
```

Ling Bridge 当前支持范围是 BF16、TP=CP=PP=ETP=1，支持 EP/DP；不能把本次验证外推到其他并行划分或 FP8 配置。

## 9. 产物、日志与后续维护

`${VERL_STACK}` 中保留：

- `env.sh`、`reinstall.sh`、`build_te.sh`、`verify_native_stack.py`。
- TE wheel、`libstdc++.so.6.0.30`、`wheel.sha256`。
- `shared_cache_defaults.py`、`pin_flashinfer_payload.py`。
- `before-install-20261030.txt`、`after-install-20261030.txt`、`te-build.log`。
- `native-stack-test.log`、`attention-test.log`、`bridge-test.log`、`checkpoint-check.log`、`pip-check.log`。

完整四卡记录位于 `${VERL_REPO}/output/ling3_local_smoke_20261030/`：`result.json`、`log_rank0.log`、`config.yaml`、`overrides.yaml`、`environment.txt`、`ray_logs/`，以及空验证集、Apex、Triton 缓存、FP32 Adam OOM 等前几次失败日志。

维护时注意两点：

1. 当前 `uv.lock` 仍会选择上游预编译 TE wheel，直接 `uv sync` 可能覆盖本地修复。训练使用已有 `.venv/bin/python`；若同步后出现兼容性回退，按本文重新恢复并验证。
2. 本次没有清理全部历史依赖冲突。`uv pip check` 仍报告 outlines、tensordict、aiobotocore、cusparselt、xformers 元数据及 s3fs 等问题，详见日志。通过的结论限于上述实际测试路径，不代表所有可选功能均兼容。

以后升级 Torch、CUDA 或 vLLM 时，应重新核对 TE / FA 的 Torch ABI、FlashInfer Python / cubin 配对和系统符号要求，再重跑第 6、7 节验证；只看到 `import torch` 成功不足以证明整套训练环境可用。
