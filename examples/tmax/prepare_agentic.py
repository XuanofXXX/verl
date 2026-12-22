"""Build V1 inputs offline from a qualified TMax pool and pinned Terminal-Bench 2 templates."""

import argparse
import json
from pathlib import Path

import pandas as pd
import tomllib
import yaml

from examples.tmax.tasks import SYSTEM_PROMPT, inspect_task

ROOT = Path(__file__).resolve().parents[2]
TB2 = "terminal_bench_2"
EXCLUDED = {
    "dna-assembly",
    "dna-insert",
    "protein-assembly",
    "break-filter-js-from-html",
    "crack-7z-hash",
    "password-recovery",
    "vulnerable-secret",
}


def build_test_rows(tasks_root, templates):
    rows, pinned = [], {}
    for name in sorted(set(templates) - EXCLUDED):
        task = tasks_root / name
        instruction, digest = inspect_task(task)
        entry = templates[name]
        image = tomllib.loads((task / "task.toml").read_text()).get("environment", {}).get("docker_image")
        if not entry.get("template") or entry.get("docker_image") != image:
            raise ValueError(f"Missing or mismatched Terminal-Bench template: {name}")
        if entry.get("task_sha256", digest) != digest:
            raise ValueError(f"Changed Terminal-Bench task: {name}")
        pinned[name] = dict(entry, task_sha256=digest)
        rows.append(
            {
                "data_source": TB2,
                "agent_name": TB2,
                "ability": "terminal",
                "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}],
                "reward_model": {"style": "rule", "ground_truth": ""},
                "extra_info": {
                    "task_dir": str(task),
                    "task_sha256": digest,
                    "template": entry["template"],
                    "index": len(rows),
                    "split": "test",
                },
            }
        )
    return pd.DataFrame(rows), pinned


def check_splits(train, test):
    seen_tasks, seen_prompts = set(), set()
    for frame, source, split in ((train, "tmax", "train"), (test, TB2, "test")):
        if frame.empty or set(frame.agent_name) != {source} or set(frame.data_source) != {source}:
            raise ValueError(f"Expected only {source} rows in {split}")
        for index, row in enumerate(frame.itertuples()):
            info = row.extra_info
            if info["split"] != split or info["index"] != index:
                raise ValueError(f"Invalid {split} metadata at {index}")
            digest = info["task_sha256"]
            prompt = row.prompt[-1]["content"].strip()
            if digest in seen_tasks or prompt in seen_prompts:
                raise ValueError(f"Duplicate task or prompt in {split}: {index}")
            seen_tasks.add(digest)
            seen_prompts.add(prompt)


def check_test_assets(train, test_path, sandbox):
    test = pd.read_parquet(test_path)
    check_splits(train, test)
    if sandbox.get("template_pool"):
        raise ValueError("Terminal-Bench must use pinned templates")
    pinned = json.loads(Path(sandbox["template_map"]).read_text())
    if set(pinned) != {Path(info["task_dir"]).name for info in test.extra_info} or set(pinned) & EXCLUDED:
        raise ValueError("Terminal-Bench test set does not match the eligible pinned templates")
    for row in test.itertuples():
        info = row.extra_info
        instruction, digest = inspect_task(info["task_dir"])
        entry = pinned[Path(info["task_dir"]).name]
        if (
            digest != info["task_sha256"]
            or digest != entry["task_sha256"]
            or not info["template"]
            or info["template"] != entry["template"]
            or instruction != row.prompt[-1]["content"]
        ):
            raise ValueError(f"Stale Terminal-Bench task or template: {info['task_dir']}")
    return len(test)


def prepare(pool, tasks_root, template_map):
    # Preserve the old split on disk for historical runs. Only the merged file goes to V1.
    subset = json.loads((pool / "subset.json").read_text())
    parts = [pd.read_parquet(pool / "train.parquet")]
    if subset["valid_size"]:
        parts.append(pd.read_parquet(pool / "valid.parquet"))
    train = pd.concat(parts, ignore_index=True)
    if len(train) != subset["count"] or {Path(r["task_dir"]).name for r in train.extra_info} != set(subset["tasks"]):
        raise ValueError("Training data must cover the complete qualified TMax subset")
    train["extra_info"] = [dict(info, index=i, split="train") for i, info in enumerate(train.extra_info)]
    templates = json.loads(template_map.read_text())
    names = {p.parent.name for p in tasks_root.glob("*/task.toml")} - EXCLUDED
    if names != set(templates) - EXCLUDED:
        raise ValueError("Terminal-Bench tasks and template inventory disagree")
    test, pinned = build_test_rows(tasks_root, templates)
    check_splits(train, test)

    output = pool / "agentic"
    output.mkdir(exist_ok=True)
    train.to_parquet(output / "train.parquet", index=False)
    test.to_parquet(output / "test.parquet", index=False)
    test_map = output / "terminal_bench_templates.json"
    test_map.write_text(json.dumps(pinned, indent=2))
    (agent,) = yaml.safe_load((pool / "agent_loop.yaml").read_text())
    sandbox = dict(agent["sandbox"], template_map=str(test_map), disk_tmpdir=True)
    sandbox.pop("template_pool", None)
    agents = [agent, dict(agent, name=TB2, sandbox=sandbox)]
    agent_path = output / "agent_loop.yaml"
    agent_path.write_text(yaml.safe_dump(agents, sort_keys=False))
    trainer = yaml.safe_load((pool / "trainer.yaml").read_text())
    trainer["data"].update(train_files=str(output / "train.parquet"), val_files=[str(output / "test.parquet")])
    if "pool_agent_config" in trainer["data"]:
        trainer["data"]["pool_agent_config"] = str(agent_path)
    trainer["actor_rollout_ref"]["rollout"]["agent"]["agent_loop_config_path"] = str(agent_path)
    (output / "trainer.yaml").write_text(yaml.safe_dump(trainer, sort_keys=False))
    (output / "README.md").write_text(
        f"# Qwen3.5 Agentic\n\n训练集为上级目录验收通过的全部 {len(train)} 道 TMax 题，"
        "合并历史分割，保留原训练顺序，按新顺序重编索引。\n\n"
        f"测试集为 Terminal-Bench 2 的 {len(test)} 道题，按目录名排序，使用固定 ME2B 模板。"
        "排除生物序列构建、凭据攻击与攻击性漏洞利用题。详见 examples/tmax/README_ME2B.md。\n"
    )
    print(f"Prepared {len(train)} TMax training tasks and {len(test)} Terminal-Bench 2 test tasks in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, default=ROOT / "data/tmax_me2b/pool4000")
    parser.add_argument("--tasks-root", type=Path, default=ROOT / "benchmark/terminal-bench-2")
    parser.add_argument(
        "--template-map",
        type=Path,
        default=ROOT / "benchmark/harbor_me2b/runs/qwen35-full89-262k-infra-fixed/templates.json",
    )
    args = parser.parse_args()
    prepare(args.pool.resolve(), args.tasks_root.resolve(), args.template_map)
