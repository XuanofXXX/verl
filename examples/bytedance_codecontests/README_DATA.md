# 给 CodeContests 数据补充 checker 源码

本入口只准备数据：按题目身份匹配 ByteDance checker，将源码加入已经存在的
CodeContests 测试记录。它不编译 checker、不执行模型程序，也不需要 sandbox 服务。
在仓库根目录运行以下命令，复用已有 `.venv`。

## 下载输入数据

原始题面和测试使用 `deepmind/code_contests`。先按
[CodeContests 下载说明](../codecontests/README_DATA.md)下载完整原始分片到
`data/codecontests/raw/`；本入口需要原始分片，而不是转换后的 verl Parquet。

checker 来自
[ByteDance-Seed/Code-Contests-Plus](https://huggingface.co/datasets/ByteDance-Seed/Code-Contests-Plus)。
只下载根目录 `part-*-of-*.parquet`，不下载 `ccplus_1x` 至 `ccplus_5x` 等测试版本子目录：

```bash
uv pip install --python .venv/bin/python huggingface_hub pyarrow

# 如需 Hugging Face mirror，启用此行；已有 endpoint 时保留原值。
# export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="ByteDance-Seed/Code-Contests-Plus",
    repo_type="dataset",
    allow_patterns=["part-*-of-*.parquet"],
    local_dir="data/codecontestsplus/raw",
)
PY
```

需要固定数据版本时，给 `snapshot_download` 增加 `revision="<commit hash>"`。
读取前会检查分片编号完整性；下载没有完成就执行转换会报错。
整个下载目录和转换结果都放在已被 Git 忽略的 `data/`，不提交数据。

## 准备单轮数据

```bash
.venv/bin/python -m examples.bytedance_codecontests.prepare_data \
  --input-dir data/codecontests/raw \
  --checker-dir data/codecontestsplus/raw \
  --output-dir data/codecontests/checkers
```

输出目录必须尚不存在。脚本在临时目录完成所有选中 split 后，再发布整个输出目录：

- `train.parquet`、`valid.parquet`、`test.parquet`：保留原题面、测试和 split，增加 checker 字段。
- `manifest.json`：记录输入路径、checker 数量及逐 split 的读入、保留和排除数量。

只转换部分 split，或先准备少量数据时：

```bash
.venv/bin/python -m examples.bytedance_codecontests.prepare_data \
  --input-dir data/codecontests/raw \
  --checker-dir data/codecontestsplus/raw \
  --splits valid --limit 2 \
  --output-dir data/codecontests/checkers_preview
```

`--limit` 是每个 split 保留的题数，默认 0 表示不限。

## 多轮格式与匹配规则

在同一命令增加 `--multi-turn`，并更换输出目录，即可生成工具多轮数据格式：

```bash
.venv/bin/python -m examples.bytedance_codecontests.prepare_data \
  --input-dir data/codecontests/raw \
  --checker-dir data/codecontestsplus/raw --multi-turn \
  --output-dir data/codecontests/checkers_multiturn
```

多轮工具参数只含原 public tests 及同题 checker；隐藏测试不进入 prompt 或工具反馈参数。
实际运行这种数据需要另行配置对应 agent、工具和执行奖励，本转换命令本身只写元数据。

匹配使用平台和题号：Codeforces 使用 `cf_contest_id` / `cf_index`，其他支持的平台使用
原题名中的 ID。同名但平台不同的题目不会混用。找不到 checker 的题目直接排除；
文件输入输出题、没有测试的题继续沿用原转换器的排除规则。保留的记录设置
`extra_info.requires_checker=true`，在最终 ground truth 中保存 checker 源码。

这里不生成测试、不使用 ByteDance 新测试版本、不重新划分原始 CodeContests split。
身份匹配并不证明 checker 与原始测试兼容；真实训练前应另行核对兼容性。
数据准备不需要 `g++`、testlib 或任何执行服务。
