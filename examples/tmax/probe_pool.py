"""Exercise a one-slot pool through V1 dataset fetches and the real Harbor worker."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import yaml
from hydra import compose, initialize_config_dir
from torchdata.stateful_dataloader import StatefulDataLoader

from examples.tmax.pool_client import endpoint
from examples.tmax.remote_sandbox import RemoteHarborSandbox
from verl.trainer.ppo.utils import create_rl_dataset


async def probe(config_path, output):
    settings = yaml.safe_load(config_path.read_text())[0]["sandbox"]
    if settings["template_pool"]["capacity"] != 1:
        raise ValueError("Use an isolated one-slot configuration for the eviction probe")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    log_dir = str(output / "trials")
    with initialize_config_dir(config_dir=str(config_path.parent), version_base=None):
        trainer = compose(config_name="trainer")
    trainer.tmax.sandbox.log_dir = log_dir
    trainer.data.filter_overlong_prompts = False
    dataset = create_rl_dataset(
        [trainer.data.train_files, *trainer.data.val_files], trainer.data, tokenizer=None, processor=None
    )
    if len(dataset) < 2:
        raise ValueError("Need two distinct qualified tasks")
    results = []
    root = endpoint(log_dir).parent

    async def episode(info, verify):
        env = RemoteHarborSandbox(info["task_dir"], info["task_sha256"], log_dir=log_dir, **settings)
        start = time.monotonic()
        try:
            await env.start()
            elapsed = time.monotonic() - start
            task = json.loads((env.paths.trial_dir / "task.json").read_text())
            check = await env.execute("test ! -e /tmp/pool-probe && touch /tmp/pool-probe")
            if check["exit_code"]:
                raise RuntimeError("Trial isolation check failed")
            if verify and await env.verify() != 0:
                raise RuntimeError("Unexpected no-op reward")
            return dict(template=task["template"], start_seconds=round(elapsed, 3), trial=str(env.paths.trial_dir))
        finally:
            await env.close()

    with dataset.rollout_context():
        for index, copies in [(0, 2), (1, 1), (0, 1)]:
            start = time.monotonic()
            loader = StatefulDataLoader(dataset, sampler=[index], num_workers=1, collate_fn=list)
            info = list(loader)[0][0]["extra_info"]
            while True:
                ready = [
                    p
                    for p in root.glob("tmax-pool-*/templates.json")
                    if (p.parent / "owned.json").exists() and Path(info["task_dir"]).name in json.loads(p.read_text())
                ]
                if ready:
                    break
                if time.monotonic() - start > settings["template_pool"]["wait_timeout"]:
                    raise TimeoutError(f"Prefetch failed; inspect {root}/pool.log")
                await asyncio.sleep(0.25)
            wait = time.monotonic() - start
            async with asyncio.TaskGroup() as group:
                jobs = [group.create_task(episode(info, i == 0 and len(results) < 2)) for i in range(copies)]
            trials = [job.result() for job in jobs]
            if len({r["template"] for r in trials}) != 1:
                raise RuntimeError("Concurrent rollouts used different templates")
            row = dict(task=Path(info["task_dir"]).name, prefetch_seconds=round(wait, 3), trials=trials)
            results.append(row)
            (output / "timings.json").write_text(json.dumps(results, indent=2) + "\n")
            print(row, flush=True)
    if list(root.glob("*/owned.json")) or len(list(root.glob("*/retired.json"))) != 3:
        raise RuntimeError("Expected three retired templates and no outstanding leases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(probe(args.config.resolve(), args.output.resolve()))
