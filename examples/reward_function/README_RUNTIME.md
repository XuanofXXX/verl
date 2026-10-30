# IFBench 训练奖励的 worker 运行环境

`ifbench_ifeval_reward.py` 在 Ray reward worker 中评分。verifier 及 NLTK 资源必须在实际
worker 节点可读，不能只保证提交命令的 shell 可以找到它们。

本仓库现有 wrapper 使用 `data/IFBench` 下的平铺版 `instructions_registry.py`、
`instructions.py` 和 `instructions_util.py`。该目录是外部依赖，不在代码提交中；
需要与实验一致的 verifier 版本。上游 [IFBench](https://github.com/allenai/IFBench)
已提供 namespaced 包，不能假定任意新版本的目录结构都与该 wrapper 一致。

## 准备现有 verifier 的依赖与 NLTK 资源

在仓库根目录复用 `.venv`，安装对应 verifier 自带的 requirements：

```bash
uv pip install --python .venv/bin/python -r data/IFBench/requirements.txt
export NLTK_DATA="$PWD/data/IFBench/nltk_data"
.venv/bin/python -m nltk.downloader -d "$NLTK_DATA" \
  punkt punkt_tab stopwords averaged_perceptron_tagger_eng
```

这些下载落到已被 Git 忽略的 `data/`。运行节点需要相同依赖和可访问的资源路径。
verifier 中涉及 spaCy 英文模型的规则还需要在同一环境安装该模型：

```bash
.venv/bin/python -m spacy download en_core_web_sm
```

当前奖励 wrapper 在 NLTK 资源已经存在时跳过重复下载；资源缺失时仍会调用原下载器。
因此应在训练前准备资源，而不是依赖 reward worker 临时联网下载。

## 传给训练 worker

`verl/trainer/runtime_env.yaml` 为当前共享工作区设置了明确的 NLTK_DATA 路径，并排除
缓存及大体积运行产物。这个默认路径是本工作区的设置，其他 checkout/节点需要改为自己的
实际可读位置，不能只复制原机器的绝对路径。

直接启动训练时，也可以显式通过 trainer 的 Ray runtime env 传入自己的目录：

```bash
.venv/bin/python -m verl.trainer.main_ppo \
  actor_rollout_ref.model.path=/absolute/path/to/model \
  +ray_kwargs.ray_init.runtime_env.env_vars.NLTK_DATA="$PWD/data/IFBench/nltk_data"
```

上面只展示资源传递选项；仍需配置训练数据、奖励函数、并行方式和其他模型参数。
这个配置经由公共 `run_ppo` 路径合并到 `ray.init(runtime_env=...)`，用于 V1 trainer 的
worker 环境。共享 YAML 只有被启动命令加载时才生效，不会自动读取到每次直接启动中。

## CPU 验证

```bash
.venv/bin/python -m pytest -q tests/trainer/ppo/v1/test_reward_runtime_env_on_cpu.py
```

测试使用真实 Hydra 配置及 V1 入口分派/运行环境合并逻辑，替换 Ray actor 调用，不会
下载资源、创建 worker 或运行训练。它验证默认资源路径和显式覆盖都能传到 Ray 初始化参数。
