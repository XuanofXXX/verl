"""Create a resolved agent config and preflight it without starting Ray or a model."""

import argparse
import json
import os
import subprocess
from pathlib import Path

import yaml


def configure(args):
    repo = Path(__file__).resolve().parents[2]
    root = args.data_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    default_map = root / "templates.json" if args.pool_capacity else Path("data/tmax_me2b/templates/templates.json")
    settings = {
        "python": str((repo / ".venv-harbor/bin/python").absolute()),
        "repo_dir": str(repo),
        "api_key_file": str(args.api_key_file.resolve()),
        "template_map": str((args.template_map or default_map).resolve()),
        "allow_adapted_environment": True,
        "command_timeout": 60,
        "output_chars": 8192,
        "setup_timeout": 900,
        "verifier_timeout": 600,
        "cleanup_timeout": 120,
    }
    # Hope workers need not have this host's /data/webapps/appenv.
    # Pin only non-secret routing settings, not the parent process environment.
    settings["connection_env"] = json.loads(
        subprocess.check_output(
            [
                settings["python"],
                "-c",
                "import json; from me2b.connection_config import ConnectionConfig as C; "
                "print(json.dumps({'E2B_DOMAIN': C._domain(), 'E2B_API_URL': C._api_url()}))",
            ],
            cwd=repo,
            text=True,
        )
    )
    if args.sandbox_env:
        settings["persistent_env"] = json.loads(args.sandbox_env.read_text())
    if args.pool_capacity:
        shared = args.shared_base or root.parent / "shared-base/manifest.json"
        if args.shared_base and not shared.is_file():
            raise ValueError(f"Missing shared base manifest: {shared}")
        settings["template_pool"] = {
            "capacity": args.pool_capacity,
            "workers": args.pool_workers,
            "wait_timeout": args.pool_wait_timeout,
            "base": args.base,
            "shared_base": str(shared.resolve()) if shared.is_file() else None,
            "manifest": str(root / "manifest.json"),
        }
    config = [
        {
            "name": "tmax",
            "_target_": "examples.tmax.agent_loop.TMaxAgentLoop",
            "sandbox_backend": "me2b",
            "max_turns": args.max_turns,
            "max_concurrent": args.max_concurrent,
            "sandbox": settings,
        }
    ]
    target = root / "agent_loop.yaml"
    target.write_text(yaml.safe_dump(config, sort_keys=False))
    # Resolve shared paths before Ray serialization: remote actors need not inherit shell variables.
    subset = root / "subset.json"
    train_only = subset.exists() and json.loads(subset.read_text()).get("valid_size") == 0
    trainer = {
        "defaults": ["ppo_tmax_me2b", "_self_"],
        "hydra": {"searchpath": [f"file://{repo}/verl/trainer/config"]},
        "data": {
            "train_files": str(root / "train.parquet"),
            "val_files": [] if train_only else [str(root / "valid.parquet")],
        },
        "actor_rollout_ref": {"rollout": {"agent": {"agent_loop_config_path": str(target)}}},
    }
    if args.pool_capacity:
        trainer["data"].update(
            custom_cls={"path": "pkg://examples.tmax.pool_dataset", "name": "PooledTMaxDataset"},
            pool_agent_config=str(target),
            pool_log_dir="${tmax.sandbox.log_dir}",
        )
    (root / "trainer.yaml").write_text(yaml.safe_dump(trainer, sort_keys=False))
    runtime = yaml.safe_load((repo / "verl/trainer/runtime_env.yaml").read_text())
    # The Harbor child accesses these assets by absolute shared paths.
    runtime.setdefault("excludes", []).extend([".venv-harbor/", "benchmark/"])
    (root / "runtime_env.yaml").write_text(yaml.safe_dump(runtime, sort_keys=False))
    print(target)


def qualified_base(task, digest, entry, base, shared, env):
    """Keep the original recipe even if a matching shared base became available later."""
    inherited = shared if entry.get("shared_base_template") else None
    if (
        entry.get("status") != "success"
        or entry.get("task_sha256") != digest
        or entry.get("company_base") != (inherited["alias"] if inherited else base)
        or entry.get("shared_base_template") != (inherited["template"] if inherited else None)
        or entry.get("build_run_env", {}) != env
        or (inherited and not (task / "environment/Dockerfile").read_text().startswith(inherited["dockerfile_prefix"]))
    ):
        raise ValueError(f"Pool recipe changed after qualification: {task}")
    return inherited


def preflight(path, train_batch_size=1):
    import pandas as pd

    path = path.resolve()
    agents = yaml.safe_load(path.read_text())
    agentic = len(agents) == 2 and agents[1]["name"] == "terminal_bench_2"
    root = path.parent.parent if agentic else path.parent
    if not (path.parent / "trainer.yaml").is_file() or not (root / "runtime_env.yaml").is_file():
        raise ValueError("Run configure_me2b to generate the trainer and Ray runtime configuration")
    config = agents[0]["sandbox"]
    key = Path(config["api_key_file"])
    if not key.is_file() or not key.read_text().strip():
        raise ValueError("Configure a nonempty api_key_file on the shared filesystem")
    if key.stat().st_mode & 0o077:
        raise ValueError("Restrict api_key_file permissions with chmod 600")
    mapping = json.loads(Path(config["template_map"]).read_text())
    from examples.tmax.tasks import inspect_task

    train = pd.read_parquet(path.parent / "train.parquet")
    subset_path = root / "subset.json"
    subset = json.loads(subset_path.read_text()) if subset_path.exists() else {}
    train_only = agentic or subset.get("valid_size") == 0
    valid = train.iloc[:0] if train_only else pd.read_parquet(root / "valid.parquet")
    evaluation = f"{len(valid)} validation"
    if agentic:
        from examples.tmax.prepare_agentic import check_test_assets

        count = check_test_assets(train, path.parent / "test.parquet", agents[1]["sandbox"])
        evaluation = f"{count} Terminal-Bench 2 test"
    if train.empty or (not train_only and valid.empty):
        raise ValueError("Missing qualified tasks")
    if len(train) < train_batch_size:
        raise ValueError(f"Need at least {train_batch_size} training tasks; found {len(train)}")
    if set(r["task_sha256"] for r in train.extra_info) & set(r["task_sha256"] for r in valid.extra_info):
        raise ValueError("Training and validation tasks overlap")
    if subset_path.exists():
        names = [Path(info["task_dir"]).name for info in list(train.extra_info) + list(valid.extra_info)]
        if len(names) != subset["count"] or set(names) != set(subset["tasks"]):
            raise ValueError("Training/validation data must contain exactly the fixed task subset")
        if set(mapping) != set(subset["tasks"]):
            raise ValueError("Template map must contain exactly the fixed task subset")
    pool = config.get("template_pool")
    if pool:
        manifest = json.loads(Path(pool["manifest"]).read_text())
        allowed = {r["task_sha256"]: r["task_dir"] for r in manifest["tasks"]}
        shared = json.loads(Path(pool["shared_base"]).read_text()) if pool.get("shared_base") else None
        if min(pool["capacity"], pool["workers"], pool["wait_timeout"]) < 1:
            raise ValueError("Invalid template pool limits")
    for info in list(train.extra_info) + list(valid.extra_info):
        _, digest = inspect_task(info["task_dir"])
        entry = mapping.get(Path(info["task_dir"]).name, {})
        if digest != info["task_sha256"] or digest != entry.get("task_sha256") or not entry.get("template"):
            raise ValueError(f"Missing/stale task template: {info['task_dir']}")
        if pool:
            if allowed.get(digest) != info["task_dir"]:
                raise ValueError(f"Pool manifest mismatch: {info['task_dir']}")
            qualified_base(
                Path(info["task_dir"]), digest, entry, pool["base"], shared, config.get("persistent_env", {})
            )
        elif info.get("template") != entry["template"]:
            raise ValueError(f"Template changed since qualification: {info['task_dir']}")
    subprocess.run(
        [
            config["python"],
            "-c",
            "from importlib.metadata import version; "
            "assert version('harbor') == '0.24.0'; assert version('mt-e2b') == '0.0.7'; "
            "from harbor_me2b.environment import Me2BEnvironment",
        ],
        check=True,
        cwd=config["repo_dir"],
        env=os.environ
        | {
            "PYTHONPATH": f"{config['repo_dir']}:{config['repo_dir']}/benchmark",
        },
    )
    print(f"Preflight passed: {len(train)} train, {evaluation} tasks; pinned Harbor subprocess available")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", type=Path)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--data-dir", type=Path, default=Path("data/tmax_me2b"))
    parser.add_argument("--template-map", type=Path)
    parser.add_argument(
        "--api-key-file", type=Path, default=Path(os.environ.get("E2B_API_KEY_FILE") or "../../.secrets/e2b_api_key")
    )
    parser.add_argument("--sandbox-env", type=Path)
    parser.add_argument("--pool-capacity", type=int, default=0, help="Maximum job-owned task templates, zero pins IDs")
    parser.add_argument("--pool-workers", type=int, default=2)
    parser.add_argument("--pool-wait-timeout", type=int, default=1800)
    parser.add_argument("--base", default="ubuntu-22")
    parser.add_argument("--shared-base", type=Path)
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--max-concurrent", type=int, default=4)
    args = parser.parse_args()
    if args.preflight:
        preflight(args.preflight, args.train_batch_size)
    else:
        if min(args.max_turns, args.max_concurrent) < 1:
            parser.error("turn and concurrency limits must be positive")
        if args.pool_capacity < 0 or min(args.pool_workers, args.pool_wait_timeout) < 1:
            parser.error("Invalid pool limits")
        configure(args)
