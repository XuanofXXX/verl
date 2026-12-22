# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Prepare AgentEval ScienceWorld validation rows and freeze their task identities."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import httpx

from examples.scienceworld.environment import SYSTEM_PROMPT, ScienceWorldEnvironment, validate_server_url


def read_task_ids(path):
    records = json.loads(Path(path).read_text())
    ids = []
    for record in records:
        item_id = record["item_id"]
        prefix, number = item_id.rsplit("_", 1)
        if prefix != "sciworld" or not number.isdecimal():
            raise ValueError(f"Expected a ScienceWorld AgentEval item_id, got {item_id!r}")
        ids.append(int(number))
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("ScienceWorld task IDs must be nonempty and unique")
    return ids


async def build_rows(task_ids, server_url, client):
    """Resolve each benchmark ID once; runtime reset verifies the same task/variation."""
    env = ScienceWorldEnvironment(client, server_url, task_ids[0])
    rows = []
    try:
        await env.create()
        for task_id in task_ids:
            env.task_id = task_id
            observation = await env.reset()
            task_name, variation = env.task
            rows.append(
                {
                    "data_source": "scienceworld/agent_eval",
                    "agent_name": "scienceworld",
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": observation},
                    ],
                    "ability": "science",
                    "reward_model": {"style": "rule", "ground_truth": ""},
                    "extra_info": {
                        "index": task_id,
                        "split": "agent_eval",
                        "scienceworld_server": server_url,
                        "scienceworld_task_id": task_id,
                        "scienceworld_task_name": task_name,
                        "scienceworld_variation": variation,
                    },
                }
            )
    finally:
        await env.close()
    return rows


async def prepare(args):
    import datasets

    source = Path(args.input)
    task_ids = read_task_ids(source)
    server_url = validate_server_url(args.env_server_base)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Choose a new output path instead of overwriting {output}")
    async with httpx.AsyncClient(timeout=args.request_timeout, trust_env=False) as client:
        rows = await build_rows(task_ids, server_url, client)
    output.parent.mkdir(parents=True, exist_ok=True)
    datasets.Dataset.from_list(rows).to_parquet(str(output))
    manifest = {
        "source": str(source.resolve()),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "server_url": server_url,
        "tasks": len(rows),
        "prompt_protocol": "single_action_verl",
        "task_identities": [row["extra_info"] for row in rows],
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(rows)} ScienceWorld validation tasks to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="AgentGym/AgentEval sciworld_test.json")
    parser.add_argument("--env-server-base", required=True, help="CPU service URL reachable from all rollout nodes")
    parser.add_argument("--output", default="data/scienceworld/agent_eval.parquet")
    parser.add_argument("--request-timeout", type=float, default=120)
    asyncio.run(prepare(parser.parse_args()))
