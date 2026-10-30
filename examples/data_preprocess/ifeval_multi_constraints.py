"""Convert AllenAI IF_multi_constraints_upto5 parquet to verl's RL schema.

The source dataset has ``messages`` and ``ground_truth`` columns.  verl's
RLHFDataset/reward managers instead require ``prompt``, ``data_source``, and
``reward_model.ground_truth``.

Example:
    python examples/data_preprocess/ifeval_multi_constraints.py \
      --input /path/train-00000-of-00001.parquet \
      --output data/ifeval_multi_constraints/train.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import datasets


def convert(example: dict, index: int) -> dict:
    return {
        "data_source": "ifeval",
        "prompt": example["messages"],
        "ability": "instruction_following",
        "reward_model": {"style": "rule", "ground_truth": example["ground_truth"]},
        "extra_info": {
            "index": index,
            "key": example["key"],
            "dataset": example["dataset"],
            "constraint_type": example["constraint_type"],
            "constraint": example["constraint"],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Source IF_multi_constraints parquet.")
    parser.add_argument("--output", required=True, help="Destination verl-format train parquet.")
    parser.add_argument("--val-output", default=None, help="Optional held-out validation parquet.")
    parser.add_argument("--val-size", type=int, default=0, help="Number of deterministic held-out validation rows.")
    args = parser.parse_args()
    if (args.val_size > 0) != (args.val_output is not None):
        parser.error("--val-size (> 0) and --val-output must be specified together")

    source = datasets.load_dataset("parquet", data_files=args.input, split="train")
    if args.val_size >= len(source):
        parser.error(f"--val-size must be less than dataset size ({len(source)})")
    # The script accepts either the original AllenAI parquet (``messages``) or
    # a previously converted verl parquet (``prompt``). This makes it safe to
    # create a held-out split after an initial one-file conversion.
    is_verl_format = "prompt" in source.column_names
    if not is_verl_format and "messages" not in source.column_names:
        parser.error("input must contain either original 'messages' or verl 'prompt' column")

    # Split before conversion so the train/validation parquet files are disjoint.
    if args.val_size:
        validation = source.select(range(args.val_size))
        source = source.select(range(args.val_size, len(source)))
    converted = (
        source
        if is_verl_format
        else source.map(convert, with_indices=True, remove_columns=source.column_names, desc="Converting IFEval")
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    converted.to_parquet(str(output))
    print(f"Wrote {len(converted)} train examples to {output}")
    if args.val_size:
        converted_val = (
            validation
            if is_verl_format
            else validation.map(
                convert, with_indices=True, remove_columns=validation.column_names, desc="Converting IFEval validation"
            )
        )
        val_output = Path(args.val_output)
        val_output.parent.mkdir(parents=True, exist_ok=True)
        converted_val.to_parquet(str(val_output))
        print(f"Wrote {len(converted_val)} validation examples to {val_output}")
    print(converted.features)


if __name__ == "__main__":
    main()
