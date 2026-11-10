# 用模型采样做训练数据预筛选

对每道题采样 N 次，使用已经接入的多轮工具与完整测试集奖励，保留 `0 < 正确次数 < N`
的题目，排除全对和全错的题目。`prefilter32_local.sh` 默认 N=32，只过滤 train，
valid/test 按字节复制原文件。它会实际加载模型、占用 GPU 和运行本地代码评测。
这不是 checker/validator 兼容性审计，不需要那些审计或过滤脚本。

## 输入准备

按 [checker 数据说明](../bytedance_codecontests/README_DATA.md) 下载原始数据并生成多轮记录：

```bash
.venv/bin/python -m examples.bytedance_codecontests.prepare_data \
  --input-dir data/codecontests/raw \
  --checker-dir data/codecontestsplus/raw --multi-turn \
  --output-dir data/codecontests/checkers_multiturn
```

输入目录必须有完整的 train/valid/test Parquet。
按 [checker 安装说明](../bytedance_codecontests/README_CHECKER.md) 准备 testlib 和编译器。
多轮 agent 和奖励配置见 [README_MULTITURN.md](README_MULTITURN.md)。
本入口不下载数据或模型；模型路径必须指向运行节点可访问的本地模型目录。

## 启动本地采样

在仓库根目录使用已有 `.venv`，显式选择空闲 GPU 和本地模型：

```bash
MODEL_PATH=/absolute/path/to/model \
CUDA_VISIBLE_DEVICES=0,1 \
PREFILTER_SOURCE="$PWD/data/codecontests/checkers_multiturn" \
PREFILTER_OUTPUT="$PWD/data/codecontests/checkers_multiturn_roll32" \
bash examples/codecontests/prefilter32_local.sh
```

脚本根据自身位置定位仓库，不依赖原作者的绝对路径。没有设置 MODEL_PATH 或
CUDA_VISIBLE_DEVICES 时直接报错；不会默认使用某个固定 GPU 编号。
默认两张 GPU、rollout TP=2、每题 32 次采样，prompt/response 上限分别为 8192/20480。
实际并行、长度、batch 和内存参数须按模型与硬件调整，可在命令末尾传 Hydra 覆盖项：

```bash
MODEL_PATH=/absolute/path/to/model CUDA_VISIBLE_DEVICES=0,1 \
bash examples/codecontests/prefilter32_local.sh \
  actor_rollout_ref.rollout.n=2 \
  data.max_prompt_length=4096 data.max_response_length=4096
```

`PREFILTER_SPLITS` 是逗号分隔的 split 列表，默认 `train`。
`VERL_DIR`、`PREFILTER_SOURCE`、`PREFILTER_OUTPUT` 和 `CODECONTESTS_TESTLIB` 可以通过环境变量覆盖。
输入输出目录不能相同。每次运行都会读取所有三个输入 split，以便校验来源和复制未筛选 split。

## 输出和恢复

输出位于 PREFILTER_OUTPUT，默认在已被 Git 忽略的 `data/` 中：

- `manifest.json`：解析后的配置、输入路径、split 选择及三个输入文件的 SHA256。
- `<split>.results.jsonl`：每题的二元分数、正确次数和采样次数；每批追加并刷盘。
- `progress.json`：当前 split 进度。
- train/valid/test Parquet：选中 split 只保留有对有错的题目，其余 split 复制原文件。
- `summary.json`：全部完成后的题目数量、正确次数分布和未筛选 split。
- `log_rank0.log`：shell 启动器捕获的运行日志。

输出目录有文件锁，避免同一目录并发运行。中断后用完全相同的命令重跑；配置或输入指纹
不同会拒绝恢复，需要换输出目录。结果日志已有完整记录的题目不再采样；只有末尾未写完的
一行会被截断，完整但损坏或重复的记录会报错。汇总前要求每题有 N 个二元分数且计数一致，
不会发布基于不完整结果的正式 split。

脚本使用本地 Ray 实例，退出时关闭该实例；不会调用 `ray stop`。
没有 `summary.json` 的输出不应当作完整筛选结果使用。

## 无 GPU 测试

```bash
.venv/bin/python -m pytest -q \
  tests/utils/reward_score/test_codecontests_prefilter_on_cpu.py
```

测试覆盖混合正确率筛选、不完整/不一致结果拒绝、配置拼接，以及模拟模型传输下的
真实 Parquet 输出、断点恢复、输入不变和未筛选 split 原样复制。它不运行实际模型或 GPU。
