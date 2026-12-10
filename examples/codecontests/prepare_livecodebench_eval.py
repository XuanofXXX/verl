# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Prepare the CodeContests and LiveCodeBench v6 files for joint V1 validation."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

JUDGE_REVISION = "28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24"
JUDGE_SHA256 = "b7cb6a8a69807bb868150a61742e25d7bb5328bbe01d514471b6ec43c9fa9ed2"


def write_livecodebench(source, output, schema):
    # Use the same nested Arrow types as CodeContests so RLHFDataset can concatenate them.
    with pq.ParquetFile(source) as parquet, pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for batch in parquet.iter_batches(batch_size=4):
            rows = batch.to_pylist()
            for row in rows:
                cases = row["reward_model"]["ground_truth"]
                if row["data_source"] != "LiveCodeBench_V6" or row["extra_info"]["split"] != "test":
                    raise ValueError("Expected the LiveCodeBench_V6 test split")
                if not cases["inputs"] or len(cases["inputs"]) != len(cases["outputs"]):
                    raise ValueError(f"Invalid test cases for question {row['extra_info']['index']}")
                if cases["fn_name"]:
                    instruction = f"Implement the method {cases['fn_name']} in class Solution and return the result."
                else:
                    instruction = "Read the input from stdin and write the answer to stdout."
                row["prompt"][-1]["content"] += "\n" + instruction
                row["data_source"] = "livecodebench_v6"
                row["extra_info"].update(num_tests=len(cases["inputs"]), requires_checker=False)
                row["reward_model"]["ground_truth"] = json.dumps(cases, ensure_ascii=False, separators=(",", ":"))
            writer.write_table(pa.Table.from_pylist(rows, schema=schema))


def prepare(codecontests_dir, livecodebench, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as staging:
        stage = Path(staging)
        base = f"https://raw.githubusercontent.com/LiveCodeBench/LiveCodeBench/{JUDGE_REVISION}"
        for path in ("lcb_runner/evaluation/testing_util.py", "LICENSE"):
            data = subprocess.check_output(["curl", "-fsSL", "--max-time", "30", f"{base}/{path}"])
            if path.endswith(".py") and hashlib.sha256(data).hexdigest() != JUDGE_SHA256:
                raise ValueError("LiveCodeBench judge checksum mismatch")
            (stage / Path(path).name).write_bytes(data)
        schema = pq.read_schema(codecontests_dir / "valid.parquet").remove_metadata()
        for split in ("valid", "test"):
            table = pq.read_table(codecontests_dir / f"{split}.parquet").replace_schema_metadata(None)
            # V1 groups metrics by data_source. Both original splits use "codecontests".
            name = f"codecontests_{split}"
            table = table.set_column(schema.get_field_index("data_source"), "data_source", pa.repeat(name, len(table)))
            pq.write_table(table, stage / f"{name}.parquet", compression="zstd")
        write_livecodebench(livecodebench, stage / "livecodebench_v6.parquet", schema)
        for path in sorted(stage.iterdir()):
            path.replace(output_dir / path.name)
            print(output_dir / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codecontests-dir", type=Path, required=True)
    parser.add_argument("--livecodebench", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.codecontests_dir, args.livecodebench, args.output_dir)
