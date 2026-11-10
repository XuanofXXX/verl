"""Offline 32-roll filtering using the training ToolAgentLoop and checker reward."""

import asyncio
import fcntl
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import hydra
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf


def summarize(records, size, n):
    if set(records) != set(range(size)):
        raise ValueError("Cannot export an incomplete evaluation")
    for index, record in records.items():
        scores = record["scores"]
        if len(scores) != n or any(s not in (0, 1) for s in scores):
            raise ValueError(f"Invalid rollout scores for row {index}")
        if record["n_correct"] != sum(scores):
            raise ValueError(f"Inconsistent count for row {index}")
    kept = [i for i in range(size) if 0 < records[i]["n_correct"] < n]
    return kept, dict(sorted(Counter(r["n_correct"] for r in records.values()).items()))


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def object_array(values):
    result = np.empty(len(values), dtype=object)
    result[:] = values
    return result


async def evaluate(config, source, dest, splits):
    import ray
    import torch

    from verl import DataProto
    from verl.experimental.agent_loop.agent_loop import AgentLoopManager
    from verl.experimental.reward_loop import RewardLoopManager
    from verl.workers.rollout.llm_server import LLMServerManager

    ray.init(
        address="local",
        num_cpus=32,
        object_store_memory=2 * 1024**3,
        runtime_env={
            "env_vars": {
                "TOKENIZERS_PARALLELISM": "false",
                "VERL_DIR": str(Path.cwd()),
                "CODECONTESTS_TESTLIB": os.environ["CODECONTESTS_TESTLIB"],
            }
        },
    )
    try:
        servers = await LLMServerManager.create(config)
        rewards = RewardLoopManager(config)
        agents = await AgentLoopManager.create(
            config, servers.get_client(), reward_loop_worker_handles=rewards.reward_loop_worker_handles
        )
        n = config.actor_rollout_ref.rollout.n
        reports = {}
        for split in splits:
            table = pq.read_table(source / f"{split}.parquet")
            records = {}
            journal = dest / f"{split}.results.jsonl"
            if journal.exists():
                # Only a torn final append may be discarded after interruption.
                with journal.open("rb+") as handle:
                    offset = 0
                    for line in handle:
                        if not line.endswith(b"\n"):
                            handle.truncate(offset)
                            break
                        record = json.loads(line)
                        index = record["index"]
                        if index in records or not 0 <= index < len(table):
                            raise ValueError("Duplicate/out-of-range result index")
                        records[index] = record
                        offset += len(line)
            pending = [i for i in range(len(table)) if i not in records]
            with journal.open("a", buffering=1) as handle:
                for start in range(0, len(pending), 4):
                    indices = pending[start : start + 4]
                    rows = table.take(pa.array(indices)).to_pylist()
                    inputs = []
                    for index, row in zip(indices, rows, strict=True):
                        for roll in range(n):
                            inputs.append(
                                {
                                    "raw_prompt": row["prompt"],
                                    "data_source": row["data_source"],
                                    "reward_model": row["reward_model"],
                                    "extra_info": row["extra_info"],
                                    "tools_kwargs": row["extra_info"].get("tools_kwargs", {}),
                                    "interaction_kwargs": row["extra_info"].get("interaction_kwargs", {}),
                                    "index": index,
                                    "uid": f"{split}:{index}:{roll}",
                                }
                            )
                    batch = DataProto.from_dict(
                        tensors={"dummy_tensor": torch.zeros((len(inputs), 1), dtype=torch.uint8)},
                        non_tensors={k: object_array([r[k] for r in inputs]) for k in inputs[0]},
                        meta_info={"validate": False, "global_steps": start // 4},
                    )
                    output = await agents.generate_sequences(batch)
                    scores = np.asarray(output.non_tensor_batch["acc"], dtype=float).reshape(len(rows), n)
                    for index, row_scores in zip(indices, scores, strict=True):
                        if not np.isin(row_scores, [0, 1]).all():
                            raise ValueError("Nonbinary accuracy; refusing to classify")
                        record = {
                            "index": index,
                            "scores": row_scores.astype(int).tolist(),
                            "n_correct": int(row_scores.sum()),
                            "n_rollouts": n,
                        }
                        handle.write(json.dumps(record) + "\n")
                        records[index] = record
                    handle.flush()
                    os.fsync(handle.fileno())
                    print(f"[prefilter] {split}: {len(records)}/{len(table)} completed", flush=True)
                    atomic_json(
                        dest / "progress.json", {"split": split, "completed": len(records), "total": len(table)}
                    )
            kept, distribution = summarize(records, len(table), n)
            temporary = dest / f"{split}.parquet.tmp"
            pq.write_table(table.take(pa.array(kept, type=pa.int64())), temporary)
            temporary.replace(dest / f"{split}.parquet")
            reports[split] = {"input": len(table), "kept": len(kept), "distribution": distribution}
        for split in ("train", "valid", "test"):
            if split not in splits:
                shutil.copy2(source / f"{split}.parquet", dest / f"{split}.parquet")
        atomic_json(
            dest / "summary.json",
            {
                "status": "complete",
                "filtered": reports,
                "unchanged": [s for s in ("train", "valid", "test") if s not in splits],
            },
        )
    finally:
        ray.shutdown()


@hydra.main(
    config_path="../../verl/trainer/config", config_name="ppo_codecontests_checkers_multiturn", version_base=None
)
def main(config):
    source = Path(os.environ["PREFILTER_SOURCE"]).resolve()
    dest = Path(os.environ["PREFILTER_OUTPUT"]).resolve()
    splits = os.environ.get("PREFILTER_SPLITS", "train").split(",")
    if source == dest or not set(splits) <= {"train", "valid", "test"}:
        raise ValueError("Invalid destination or splits")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = {
            "source": str(source),
            "splits": splits,
            "config": OmegaConf.to_container(config, resolve=True),
            "sha256": {
                s: hashlib.sha256((source / f"{s}.parquet").read_bytes()).hexdigest()
                for s in ("train", "valid", "test")
            },
        }
        path = dest / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Resume configuration/input mismatch; use a new output directory")
        atomic_json(path, manifest)
        asyncio.run(evaluate(config, source, dest, splits))


if __name__ == "__main__":
    main()
