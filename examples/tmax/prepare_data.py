# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Turn qualified local Harbor tasks into deterministic train/validation parquet files."""

import argparse
import hashlib
import json
from pathlib import Path

from examples.tmax.tasks import SYSTEM_PROMPT, discover_tasks, inspect_task


def prepare(tasks_root, output_dir, report_path, valid_size=128, seed=42, allow_no_oracle=False):
    import pandas as pd

    root, output = Path(tasks_root).resolve(), Path(output_dir).resolve()
    reports = json.loads(Path(report_path).read_text())
    rows, seen = [], set()
    for task in discover_tasks(root):
        report = reports.get(str(task))
        if not report or report.get("error"):
            continue
        instruction, digest = inspect_task(task)
        if report.get("task_sha256") != digest or report.get("no_op") != 0:
            continue
        if report.get("oracle") != 1 and not (allow_no_oracle and report.get("oracle") is None):
            continue
        # Keep duplicate prompts out of different splits, even if task folders differ.
        identity = hashlib.sha256(instruction.strip().encode()).hexdigest()
        if identity in seen:
            continue
        seen.add(identity)
        rows.append(
            {
                "data_source": "tmax",
                "agent_name": "tmax",
                "ability": "terminal",
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}],
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {
                    "task_dir": str(task),
                    "task_sha256": digest,
                    "oracle_verified": report.get("oracle") == 1,
                    "template": report.get("template"),
                },
            }
        )
    if valid_size < 0 or len(rows) <= valid_size:
        raise ValueError(f"Need more than valid_size={valid_size} qualified unique tasks; found {len(rows)}")
    rows.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['extra_info']['task_sha256']}".encode()).hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    for split, records in (("valid", rows[:valid_size]), ("train", rows[valid_size:])):
        if not records:
            continue
        for index, record in enumerate(records):
            record["extra_info"].update(index=index, split=split)
        pd.DataFrame(records).to_parquet(output / f"{split}.parquet", index=False)
        print(f"{split}: {len(records)} tasks")
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "tasks_root": str(root),
                "qualification_report": str(Path(report_path).resolve()),
                "seed": seed,
                "valid_size": valid_size,
                "allow_no_oracle": allow_no_oracle,
                "tasks": [r["extra_info"] for r in rows],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-root", required=True)
    parser.add_argument("--output-dir", default="data/tmax")
    parser.add_argument("--qualification-report", required=True)
    parser.add_argument("--valid-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-no-oracle", action="store_true", help="Allow tasks with a passing no-op check but no oracle"
    )
    args = parser.parse_args()
    prepare(
        args.tasks_root, args.output_dir, args.qualification_report, args.valid_size, args.seed, args.allow_no_oracle
    )
