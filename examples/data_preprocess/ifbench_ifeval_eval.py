"""Convert the official IFEval and IFBench JSONL test sets to verl parquet.

The generated files are evaluation-only: they preserve every verifier argument
in ``reward_model.ground_truth`` for the custom reward function.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def convert(input_path: Path, output_path: Path, data_source: str) -> None:
    rows = []
    with input_path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            item = json.loads(line)
            # Keep a common representation so the reward function can retain
            # multiple constraints per prompt and their ordered kwargs.
            if data_source == "ifeval":
                # Keep the established IFEval reward representation.
                ground_truth = repr([{"instruction_id": item["instruction_id_list"], "kwargs": item["kwargs"]}])
            else:
                # IFBench has prompt-dependent constraints, so preserve it for
                # the official checker in addition to its ordered arguments.
                ground_truth = repr(
                    {
                        "prompt": item["prompt"],
                        "instruction_id_list": item["instruction_id_list"],
                        "kwargs": item["kwargs"],
                    }
                )
            rows.append(
                {
                    "data_source": data_source,
                    "prompt": [{"role": "user", "content": item["prompt"]}],
                    "ability": "instruction_following",
                    "reward_model": {"style": "rule", "ground_truth": ground_truth},
                    # ``datasets.concatenate_datasets`` requires nested
                    # feature types to match across validation files. IFEval
                    # keys are integers while IFBench keys are strings.
                    "extra_info": {"index": index, "key": str(item["key"]), "dataset": data_source},
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(output_path, index=False)
    print(f"Wrote {len(rows)} {data_source} examples to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ifeval-input", type=Path, required=True)
    parser.add_argument("--ifbench-input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    convert(args.ifeval_input, args.output_dir / "ifeval.parquet", "ifeval")
    convert(args.ifbench_input, args.output_dir / "ifbench.parquet", "ifbench")


if __name__ == "__main__":
    main()
