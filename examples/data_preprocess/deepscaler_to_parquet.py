"""Convert local DeepScaleR-Preview-Dataset (deepscaler.json) to verl parquet.

Output schema matches dapo-17k.parquet so the existing math_dapo reward path
(data_source="math_dapo") works unchanged.

注意：必须用 datasets.Features 显式写 string 类型（不能用 pandas.to_parquet，
新版 pandas pyarrow 后端会写成 large_string，与 dapo/merged_test 的 string
不兼容，verl 的 concatenate_datasets 会对齐失败）。val 的 extra_info 也对齐
merged_test_dataset.parquet 的 {answer, index, question, split}，保证能和
其它 test 文件 concat。

Usage:
    python examples/data_preprocess/deepscaler_to_parquet.py \
        --input data/DeepScaleR-Preview-Dataset/deepscaler.json \
        --output-dir data/deepscaler
"""

import argparse
import json
import os

import pyarrow as pa
import pyarrow.parquet

INSTRUCTION_BEFORE = (
    "Solve the following math problem step by step. "
    "The last line of your response should be in the format of \\boxed{}.\n\n"
)
INSTRUCTION_AFTER = "\n\nRemember to output the final answer in the format of \\boxed{}."

MESSAGE = pa.struct([("role", pa.string()), ("content", pa.string())])
REWARD_MODEL = pa.struct([("ground_truth", pa.string()), ("style", pa.string())])

# 与 dapo-17k.parquet 对齐（extra_info 只有 index: string）
TRAIN_SCHEMA = pa.schema(
    [
        ("data_source", pa.string()),
        ("prompt", pa.list_(MESSAGE)),
        ("ability", pa.string()),
        ("reward_model", REWARD_MODEL),
        ("extra_info", pa.struct([("index", pa.string())])),
    ]
)

# 对齐 merged_test_dataset.parquet 的 extra_info，确保 test 文件间可 concat
VAL_SCHEMA = pa.schema(
    [
        ("data_source", pa.string()),
        ("prompt", pa.list_(MESSAGE)),
        ("ability", pa.string()),
        ("reward_model", REWARD_MODEL),
        (
            "extra_info",
            pa.struct(
                [("answer", pa.string()), ("index", pa.int64()), ("question", pa.string()), ("split", pa.string())]
            ),
        ),
    ]
)


def extract_boxed(answer: str) -> str:
    """少数 ground_truth 自带 \\[ \\boxed{...} \\] 包裹（28 条），直接用会导致
    math_dapo 对不上（模型输出 \\boxed{2018} 而 GT 是 '\\\\[\\n\\\\boxed{2018}\\n\\\\]'）。
    抽出 boxed 内层内容；没有 boxed 就原样返回。"""
    idx = answer.rfind("\\boxed{")
    if idx < 0:
        return answer
    i, depth = idx, 0
    while i < len(answer):
        if answer[i] == "{":
            depth += 1
        elif answer[i] == "}":
            depth -= 1
            if depth == 0:
                return answer[idx + len("\\boxed{") : i]
        i += 1
    return answer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="path to deepscaler.json")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--val-size", type=int, default=200, help="held-out val subset size, 0 to skip")
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    # 去重 + 过滤空答案，保持顺序稳定
    seen = set()
    problems, answers = [], []
    n_dup, n_empty = 0, 0
    for d in data:
        problem, answer = d["problem"].strip(), d["answer"].strip()
        if not answer:
            n_empty += 1
            continue
        if problem in seen:
            n_dup += 1
            continue
        seen.add(problem)
        problems.append(problem)
        answers.append(extract_boxed(answer))

    def make_rows(indices, val: bool):
        return [
            {
                "data_source": "math_dapo",
                "prompt": [
                    {
                        "role": "user",
                        "content": INSTRUCTION_BEFORE + problems[i] + INSTRUCTION_AFTER,
                    }
                ],
                "ability": "MATH",
                "reward_model": {"ground_truth": answers[i], "style": "rule-lighteval/MATH_v2"},
                "extra_info": (
                    {"answer": answers[i], "index": i, "question": problems[i], "split": "deepscaler"}
                    if val
                    else {"index": str(i)}
                ),
            }
            for i in indices
        ]

    os.makedirs(args.output_dir, exist_ok=True)
    if args.val_size > 0 and args.val_size < len(problems):
        val_idx, train_idx = range(args.val_size), range(args.val_size, len(problems))
    else:
        val_idx, train_idx = range(0), range(len(problems))

    def write_parquet(rows, schema, path):
        arrays = [pa.array([row[field.name] for row in rows], type=field.type) for field in schema]
        table = pa.Table.from_arrays(arrays, schema=schema)
        pyarrow.parquet.write_table(table, path)

    train_path = os.path.join(args.output_dir, "train.parquet")
    write_parquet(make_rows(train_idx, val=False), TRAIN_SCHEMA, train_path)
    print(f"train -> {train_path} ({len(train_idx)} rows)")

    val_path = None
    if val_idx:
        val_path = os.path.join(args.output_dir, "val.parquet")
        write_parquet(make_rows(val_idx, val=True), VAL_SCHEMA, val_path)
        print(f"val   -> {val_path} ({len(val_idx)} rows)")

    print(f"total={len(data)} kept={len(problems)} dup_removed={n_dup} empty_removed={n_empty}")

    # 自检：schema 必须是 string 而非 large_string
    for p in [train_path] + ([val_path] if val_path else []):
        schema = pa.parquet.read_schema(p)
        bad = [f.name for f in schema if f.type == pa.large_string()]
        assert not bad, f"{p} 仍有 large_string 列: {bad}"
    print("schema check ok (no large_string)")


if __name__ == "__main__":
    main()
