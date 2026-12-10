# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Prepare AIME 2026 for the math experiments' offline validation.

Source: https://huggingface.co/datasets/math-ai/aime26 (Apache-2.0).
Default: 30 questions repeated 32 times, matching AIME 2025 in merged_test_dataset.parquet.
Run before submitting training, with HF_ENDPOINT set for the local network if needed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq

REVISION = "79037aebdb6580008fb960d17cb21fd3099083e3"
SOURCE = "math-ai/aime26"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Use a local aime2026.jsonl instead of downloading it.")
    parser.add_argument("--local_save_dir", type=Path, default=Path("data/aime2026"))
    parser.add_argument("--repeats", type=int, default=32)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    if args.input:
        raw = args.input.read_bytes()
    else:
        endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
        url = f"{endpoint}/datasets/{SOURCE}/resolve/{REVISION}/aime2026.jsonl"
        with urlopen(url, timeout=30) as response:
            raw = response.read()
    examples = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if len(examples) != 30 or len({row["id"] for row in examples}) != 30:
        raise ValueError("Expected 30 distinct AIME 2026 questions (AIME I and II)")

    rows = []
    for index, example in enumerate(examples):
        question = example["problem"].strip()
        answer = str(example["answer"]).strip()
        if not question or not answer.isdecimal() or not 0 <= int(answer) <= 999:
            raise ValueError(f"Invalid question or integer answer for {example['id']}")
        answer = str(int(answer))
        prompt = (
            "Solve the following math problem step by step. "
            "The last line of your response should be in the format of \\boxed{}.\n\n"
            f"{question}\n\nRemember to output the final answer in the format of \\boxed{{}}."
        )
        rows.append(
            {
                # The built-in reward dispatcher routes aime* to math_verify.
                "data_source": "aime2026",
                "prompt": [{"content": prompt, "role": "user"}],
                "ability": "math",
                "reward_model": {"ground_truth": answer, "style": "rule"},
                "extra_info": {"answer": answer, "index": index, "question": question, "split": "test"},
            }
        )

    table = pa.Table.from_pylist(rows * args.repeats)
    provenance = {
        "source": SOURCE,
        "revision": REVISION if args.input is None else None,
        "input": str(args.input) if args.input else None,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "unique_questions": len(rows),
        "repeats": args.repeats,
    }
    table = table.replace_schema_metadata({b"aime2026_provenance": json.dumps(provenance).encode()})
    args.local_save_dir.mkdir(parents=True, exist_ok=True)
    (args.local_save_dir / "aime2026.jsonl").write_bytes(raw)
    output = args.local_save_dir / f"test_repeat{args.repeats}.parquet"
    pq.write_table(table, output)
    print(f"Saved {len(rows)} questions x {args.repeats} repeats = {table.num_rows} rows to {output}")


if __name__ == "__main__":
    main()
