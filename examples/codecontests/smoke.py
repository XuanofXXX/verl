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
"""Run reviewed correct/incorrect Python solutions on an actual CodeContests problem."""

import argparse
import json
from pathlib import Path

from examples.codecontests.prepare_data import convert_problem
from examples.codecontests.reward import evaluate, extract_code

# Written for the dataset's gcd2 statement; no downloaded solution is executed.
CORRECT = """import sys
import math
values = sys.stdin.read().split()
t = int(values[0])
for i in range(t):
    a, b = map(int, values[1 + 2*i:3 + 2*i])
    print(math.gcd(a, b))
"""
INCORRECT = """import sys
values = sys.stdin.read().split()
for _ in range(int(values[0])):
    print(-1)
"""


def run(output_dir, source_json=None):
    import requests
    from datasets import Dataset

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    if source_json:
        payload = json.loads(Path(source_json).read_text())
    else:
        response = requests.get(
            "https://datasets-server.huggingface.co/first-rows",
            params={"dataset": "deepmind/code_contests", "config": "default", "split": "train"},
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
    item = next(item for item in payload["rows"] if item["row"]["name"] == "gcd2")
    if item.get("truncated_cells"):
        raise ValueError("Dataset preview is truncated; refusing an incomplete test set")
    problem = item["row"]
    (destination / "problem.json").write_text(json.dumps(problem, ensure_ascii=False, indent=2))
    record = convert_problem(problem, "train", item["row_idx"])
    Dataset.from_list([record]).to_parquet(str(destination / "sample.parquet"))
    results = {
        "dataset": "deepmind/code_contests",
        "split": "train",
        "problem": problem["name"],
        "backend": "local reviewed solutions",
        "model_generation": False,
    }
    for name, code in [("correct", CORRECT), ("incorrect", INCORRECT)]:
        (destination / f"{name}.py").write_text(code)
        # Match the prompt's fenced-code output contract.
        solution = extract_code(f"```python\n{code}```")
        results[name] = evaluate(solution, record["reward_model"]["ground_truth"], backend="local", timeout=20)
    (destination / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    if results["correct"]["score"] != 1 or results["incorrect"]["score"] != 0:
        raise RuntimeError("CodeContests execution smoke test failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="data/codecontests/smoke")
    parser.add_argument("--source-json", help="Optional cached HF first-rows response for offline repetition")
    args = parser.parse_args()
    run(args.output_dir, args.source_json)
