# CodeContests 数据下载与准备

本入口将 [deepmind/code_contests](https://huggingface.co/datasets/deepmind/code_contests)
的原始 Parquet 分片转换为 verl RL 数据。下载和转换分开执行；转换器只读取本地文件。
本文只涉及数据准备，不需要执行器、sandbox 服务或训练平台。
以下命令在仓库根目录运行，复用已有 `.venv`。

## 下载原始数据

```bash
uv pip install --python .venv/bin/python huggingface_hub pyarrow

# 如需 Hugging Face mirror，启用此行；已有 endpoint 时保留原值。
# export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="deepmind/code_contests",
    repo_type="dataset",
    allow_patterns=["data/*.parquet"],
    local_dir="data/codecontests/raw",
)
PY
```

分片位于 `data/codecontests/raw/data/`，包含 train、valid、test。
如只需要某个 split，可将下载匹配项改为 `data/train-*.parquet` 等。
下载沿用当前代理和网络配置；可在 `snapshot_download` 添加 `revision="<commit hash>"`
固定来源版本。原始数据及输出都放在已被 Git 忽略的 `data/`，不提交数据文件。

## 转成 verl 格式

```bash
.venv/bin/python -m examples.codecontests.prepare_data \
  --input-dir data/codecontests/raw \
  --output-dir data/codecontests/prepared
```

输出 `train.parquet`、`valid.parquet`、`test.parquet`。`--input-dir` 既可以指向包含
`data/` 的下载目录，也可以直接指向分片目录。转换前会检查所有选中 split 的编号、
分片总数和 Parquet 可读性；未下完的 split 会报错，不会继续下载。
只下载了部分 split 时，显式指定 `--splits`：

```bash
.venv/bin/python -m examples.codecontests.prepare_data \
  --input-dir data/codecontests/raw --splits train \
  --limit 2 --output-dir data/codecontests/preview
```

`--limit 0` 表示保留全部可用题。脚本按批读取，并在单个 split 转换成功后原子替换
该 split 的输出。多个 split 不构成一次整体事务；重跑建议使用新的输出目录。

## 记录内容

- 题面写入 `prompt`；参考解答、private/generated 测试不写入 prompt。
- public、private、generated 测试合并到 `reward_model.ground_truth`。
- 跳过文件输入输出题和没有测试的题；测试输入输出数量不一致时报错。
- `extra_info.index` 保留原 split 内题号，便于恢复原始时间限制。
- 原始 Duration 的 seconds/nanos 转成 `time_limit_seconds`；缺失或零值记为 `null`。

需要工具多轮训练格式时，可在转换命令中增加 `--multi-turn`，并使用新的输出目录：

```bash
.venv/bin/python -m examples.codecontests.prepare_data \
  --input-dir data/codecontests/raw --multi-turn \
  --output-dir data/codecontests/multiturn
```

这种格式只把 public tests 放入工具参数；最终评分测试仍保存在 ground truth 中。
这里生成的工具名称及参数是元数据，实际运行还需要单独配置对应的 agent 和工具。

## 给旧版转换结果补时间限制

`add_time_limits.py` 为旧数据增加原题的时间限制，保留已经过滤的测试及 checker 字段。
按原始题号和题名核对身份，输出目录必须尚不存在：

```bash
.venv/bin/python -m examples.codecontests.add_time_limits \
  --input-dir data/codecontests/prepared \
  --raw-dir data/codecontests/raw \
  --output-dir data/codecontests/with_time_limits
```

该命令处理 train、valid、test 三个 split，成功后发布新目录及 `manifest.json`。
manifest 记录输入 split 的 SHA256、题数和有时间限制的题数；原始文件不改写。
