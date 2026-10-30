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
"""Prepare task records using ALFWorld's own solvable-game filtering."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from verl.experimental.agent_loop.alfworld_env import SYSTEM_PROMPT, ALFWorldProcessEnvironment


def initial_observation(game):
    env = ALFWorldProcessEnvironment(game)
    try:
        return env.reset()
    except Exception as exc:
        raise RuntimeError(f"Failed to reset ALFWorld game {game}: {exc}") from exc
    finally:
        env.close()


def prepare(data_root, output_dir, workers=1):
    import datasets
    from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
    from tqdm import tqdm

    if workers < 1:
        raise ValueError("workers must be positive")

    data_root, output_dir = Path(data_root).expanduser().resolve(), Path(output_dir).expanduser().resolve()
    config = {
        "dataset": {
            "data_path": str(data_root / "json_2.1.1/train"),
            "eval_id_data_path": str(data_root / "json_2.1.1/valid_seen"),
            "eval_ood_data_path": str(data_root / "json_2.1.1/valid_unseen"),
            "num_train_games": -1,
            "num_eval_games": -1,
        },
        "env": {"goal_desc_human_anns_prob": 0, "task_types": [1, 2, 3, 4, 5, 6]},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for split, mode in [
        ("train", "train"),
        ("valid_seen", "eval_in_distribution"),
        ("valid_unseen", "eval_out_of_distribution"),
    ]:
        games = sorted(AlfredTWEnv(config, train_eval=mode).game_files)
        if not games:
            raise ValueError(f"No solvable games for {split} under {data_root}; run alfworld-download first")
        rows = []
        # Threads only coordinate isolated environment subprocesses. map keeps
        # records in sorted game order regardless of completion order.
        executor = ThreadPoolExecutor(max_workers=workers)
        try:
            observations = executor.map(initial_observation, games)
            for index, (game, obs) in enumerate(
                tqdm(zip(games, observations, strict=True), total=len(games), desc=f"Reset {split}")
            ):
                rows.append(
                    {
                        "data_source": f"alfworld/{split}",
                        "agent_name": "alfworld",
                        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": obs}],
                        "ability": "household",
                        "reward_model": {"style": "rule", "ground_truth": ""},
                        "extra_info": {"index": index, "split": split, "game_file": game},
                    }
                )
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
        path = output_dir / f"{split}.parquet"
        datasets.Dataset.from_list(rows).to_parquet(str(path))
        print(f"Wrote {len(rows)} tasks to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True, help="ALFWORLD_DATA directory containing json_2.1.1")
    parser.add_argument("--output-dir", default="data/alfworld")
    parser.add_argument(
        "--workers", type=int, default=16, help="Number of concurrent isolated environments (default: 1)"
    )
    args = parser.parse_args()
    prepare(args.data_root, args.output_dir, workers=args.workers)
