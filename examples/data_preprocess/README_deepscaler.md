# DeepScaleR 数据准备

将 [agentica-org/DeepScaleR-Preview-Dataset](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset)
中的 `deepscaler.json` 转成 verl RL Parquet。脚本只读取本地 JSON，不会自行下载数据。
以下命令均在仓库根目录运行，复用已有 `.venv`。

## 安装依赖与下载

```bash
uv pip install --python .venv/bin/python huggingface_hub pyarrow

# 需要 Hugging Face mirror 时启用；已有 endpoint 时保留原值。
# export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

.venv/bin/python - <<'PY'
from huggingface_hub import hf_hub_download

path = hf_hub_download(
    repo_id="agentica-org/DeepScaleR-Preview-Dataset",
    repo_type="dataset",
    filename="deepscaler.json",
    local_dir="data/DeepScaleR-Preview-Dataset",
)
print(path)
PY
```

原始文件保存到 `data/DeepScaleR-Preview-Dataset/deepscaler.json`。
下载使用当前环境的网络和代理配置；不要把凭据写入脚本。
要固定数据版本，可在 `hf_hub_download` 中添加 `revision="<commit hash>"`。

## 转换

```bash
.venv/bin/python examples/data_preprocess/deepscaler_to_parquet.py \
  --input data/DeepScaleR-Preview-Dataset/deepscaler.json \
  --output-dir data/deepscaler \
  --val-size 200
```

脚本按题面去重、过滤空答案并解开答案外层的 `\boxed{...}`。
在去重后的原始顺序中，前 200 条作为验证集，其余作为训练集；不会随机打乱。
当 `--val-size` 为 0，或不小于保留题数时，全部写入训练集，不生成新的验证文件。
重新转换时建议使用新的输出目录，避免误用之前留下的 `val.parquet`。

输出为：

- `data/deepscaler/train.parquet`：`data_source=math_dapo`，含 prompt、ground truth 和训练索引。
- `data/deepscaler/val.parquet`：启用有效验证拆分时生成，额外保留答案、题面及 split。

脚本显式使用 Arrow `string` 字段，避免与其他验证集拼接时出现
`string` / `large_string` 类型不一致。`data/` 已被 Git 忽略，原始数据和输出都不提交。

## 小规模检查

可以用临时目录内的四条合成记录检查去重、空答案过滤和拆分，无需下载完整数据：

```bash
.venv/bin/python - <<'PY'
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    source = root / "sample.json"
    source.write_text(json.dumps([
        {"problem": "1+1", "answer": "2"},
        {"problem": "2+2", "answer": "4"},
        {"problem": "1+1", "answer": "2"},
        {"problem": "empty", "answer": ""},
    ]))
    subprocess.run([
        sys.executable, "examples/data_preprocess/deepscaler_to_parquet.py",
        "--input", str(source), "--output-dir", str(root / "out"), "--val-size", "1",
    ], check=True)
    assert pq.read_table(root / "out/train.parquet").num_rows == 1
    assert pq.read_table(root / "out/val.parquet").num_rows == 1
PY
```
