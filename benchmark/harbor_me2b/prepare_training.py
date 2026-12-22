"""Qualify a resumable TMax subset using pinned templates or a bounded template pool."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from examples.tmax.tasks import inspect_task
from harbor_me2b.build_training import build
from harbor_me2b.training_worker import load_credentials


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def validate_pytest(report):
    """A reward of zero alone cannot distinguish failing assertions from broken imports."""
    if report.get("error") or report.get("no_op") != 0:
        raise ValueError(f"No-op qualification failed: {report}")
    path = Path(report["no_op_trial"]) / "verifier/test-stdout.txt"
    output = path.read_text()
    if not re.search(r"collected [1-9]\d* items?", output):
        raise ValueError(f"Verifier did not collect tests: {path}")
    if re.search(r"ERROR collecting|INTERNALERROR|ModuleNotFoundError|ImportError|\d+ errors?", output):
        raise ValueError(f"Verifier has infrastructure/collection errors: {path}")
    if not re.search(r"\d+ failed", output):
        raise ValueError(f"Verifier did not run failing no-op tests: {path}")
    report["pytest_executed"] = True


def prepare(args):
    os.environ["E2B_API_KEY_FILE"] = str(args.api_key_file.resolve())
    load_credentials()
    root, output = args.tasks_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Prevent duplicate submissions and racing manifest writes on resume.
    with (output / ".prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pool = None
        if args.pool_capacity:
            from harbor_me2b.template_pool import Platform, TemplatePool

            shared = output.parent / "shared-base/manifest.json"
            platform = Platform(
                output / "pool",
                args.base,
                shared if shared.exists() else None,
                json.loads(args.sandbox_env.read_text()),
                args.attempts,
            )
            pool = TemplatePool(platform, args.pool_capacity, args.workers)
        try:
            run(args, root, output, pool)
        finally:
            if pool:
                pool.close()


def run(args, root, output, template_pool=None):
    repo = Path(__file__).resolve().parents[2]
    state_path = output / "preparation.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    identity = {
        "tasks_root": str(root),
        "count": args.count,
        "base": args.base,
        "sandbox_env": json.loads(args.sandbox_env.read_text()),
    }
    candidates_file = getattr(args, "candidates_file", None)
    if candidates_file:
        identity["candidates_sha256"] = hashlib.sha256(candidates_file.read_bytes()).hexdigest()
    if template_pool:
        identity["dynamic_templates"] = True
    if state and state["identity"] != identity:
        raise ValueError("Existing subset settings differ; use a separate output directory")
    state = state or {"identity": identity, "accepted": {}, "rejected": {}}
    names = sorted(t["name"] for t in json.loads((root / "dataset.json").read_text())["task_ids"])
    inventory_path = output.parent / "environment-inventory.json"
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text())["tasks"]
        # Prefer the common installed layer already built during the smoke test.
        # This is an initial training subset, not a representative benchmark sample.
        names.sort(key=lambda name: (not bool(inventory.get(name, {}).get("base_install_sha256")), name))
    if candidates_file:
        allowed = set(json.loads(candidates_file.read_text()))
        names = [name for name in names if name in allowed]
        if len(names) < args.count:
            raise ValueError("Not enough candidate tasks for requested count")
    seed_dir = getattr(args, "seed_subset", None)
    if seed_dir and not state_path.exists():
        seed = json.loads((seed_dir / "preparation.json").read_text())
        for key in ("tasks_root", "base", "sandbox_env"):
            if seed["identity"][key] != identity[key]:
                raise ValueError(f"Previous qualification uses different {key}")
        for name in sorted(set(names) & set(seed["accepted"])):
            if len(state["accepted"]) >= args.count:
                break
            saved = seed["accepted"][name]
            validate_pytest(saved["qualification"])
            state["accepted"][name] = saved
        print(f"Reusing {len(state['accepted'])} prior qualifications; checking asset hashes", flush=True)
    seen = set()
    for name, saved in state["accepted"].items():
        instruction, digest = inspect_task(root / name)
        if digest != saved["qualification"]["task_sha256"]:
            raise ValueError(f"Accepted task changed: {name}")
        seen.add(hashlib.sha256(instruction.strip().encode()).hexdigest())

    def one(name):
        task = root / name
        try:
            if template_pool:
                build_dir = output / "qualification" / name
                build_dir.mkdir(parents=True, exist_ok=True)
                _, digest = inspect_task(task)
                lease = template_pool.acquire(task, digest, timeout=1800)
            else:
                shared_base = output.parent / "shared-base/manifest.json"
                build_dir = output.parent / ("builds-shared" if shared_base.exists() else "builds") / name
                options = SimpleNamespace(
                    tasks_root=task,
                    output=build_dir,
                    base=args.base,
                    build_base=False,
                    workers=1,
                    attempts=args.attempts,
                    limit=1,
                    build_env=args.sandbox_env,
                    shared_base=shared_base,
                )
                build(options)
                lease = nullcontext(build_dir / "templates.json")
            with lease as mapping_path:
                mapping = json.loads(mapping_path.read_text())
                # SDK async clients are process-global. Separate processes avoid sharing
                # clients across worker threads and already-closed asyncio event loops.
                report_path = build_dir / "qualification.json"
                for _ in range(args.attempts):
                    with (build_dir / "qualification.log").open("a") as log:
                        subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "examples.tmax.qualify",
                                "--tasks-root",
                                str(task),
                                "--backend",
                                "me2b",
                                "--template-map",
                                str(mapping_path),
                                "--allow-adapted-environment",
                                "--sandbox-env",
                                str(args.sandbox_env),
                                "--report",
                                str(report_path),
                                "--log-dir",
                                str(build_dir / "trials" if template_pool else repo / "output/tmax_me2b/qualification"),
                            ],
                            check=True,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=1800,
                        )
                    report = json.loads(report_path.read_text())[str(task)]
                    if not report.get("error"):
                        break
                validate_pytest(report)
                if report.get("oracle") not in (None, 1):
                    raise ValueError("Oracle did not pass")
                if template_pool:
                    report.pop("template", None)
                return {"template": mapping[name], "qualification": report}
        except (Exception, SystemExit) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    candidates = iter(n for n in names if n not in state["accepted"] and n not in state["rejected"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {}
        while len(state["accepted"]) < args.count:
            while len(futures) < min(args.workers, args.count - len(state["accepted"])):
                if len(state["accepted"]) + len(state["rejected"]) + len(futures) >= args.max_candidates:
                    raise RuntimeError("Candidate limit reached; inspect preparation.json")
                name = next(candidates, None)
                if name is None:
                    raise RuntimeError("Exhausted candidate tasks")
                instruction = (root / name / "instruction.md").read_text().strip()
                digest = hashlib.sha256(instruction.encode()).hexdigest()
                if digest in seen:
                    state["rejected"][name] = {"error": "Duplicate instruction"}
                    continue
                seen.add(digest)
                futures[pool.submit(one, name)] = name
            finished, _ = wait(futures, return_when=FIRST_COMPLETED)
            for future in finished:
                name, result = futures.pop(future), future.result()
                bucket = "rejected" if "error" in result else "accepted"
                state[bucket][name] = result
                write_json(state_path, state)
                accepted = state["accepted"]
                write_json(output / "templates.json", {n: r["template"] for n, r in accepted.items()})
                write_json(
                    output / "qualification.json", {str(root / n): r["qualification"] for n, r in accepted.items()}
                )
                print(
                    f"{name}: {bucket}; ready {len(accepted)}/{args.count}; rejected {len(state['rejected'])}",
                    flush=True,
                )

    accepted = state["accepted"]
    # Recreate derived manifests on resume, including after the last state checkpoint.
    write_json(output / "templates.json", {n: r["template"] for n, r in accepted.items()})
    write_json(output / "qualification.json", {str(root / n): r["qualification"] for n, r in accepted.items()})
    write_json(
        output / "subset.json",
        {
            "count": args.count,
            "tasks": sorted(accepted),
            "selection": "Prefer shared base-install environments, then task-name order; unique qualified prompts",
            "valid_size": args.valid_size,
        },
    )
    python = str(repo / ".venv/bin/python")
    subprocess.run(
        [
            python,
            "-m",
            "examples.tmax.prepare_data",
            "--tasks-root",
            str(root),
            "--qualification-report",
            str(output / "qualification.json"),
            "--output-dir",
            str(output),
            "--valid-size",
            str(args.valid_size),
            "--allow-no-oracle",
        ],
        check=True,
    )
    subprocess.run(
        [
            python,
            "-m",
            "examples.tmax.configure_me2b",
            "--data-dir",
            str(output),
            "--template-map",
            str(output / "templates.json"),
            "--sandbox-env",
            str(args.sandbox_env),
            "--api-key-file",
            str(args.api_key_file),
            "--base",
            args.base,
            "--pool-capacity",
            str(args.pool_capacity),
            "--max-turns",
            str(args.max_turns),
            "--max-concurrent",
            str(args.max_concurrent),
            "--pool-workers",
            str(args.workers),
        ],
        check=True,
    )
    agent_config = output / "agent_loop.yaml"
    if getattr(args, "terminal_bench", False):
        subprocess.run([python, "-m", "examples.tmax.prepare_agentic", "--pool", str(output)], check=True)
        agent_config = output / "agentic/agent_loop.yaml"
    subprocess.run(
        [
            python,
            "-m",
            "examples.tmax.configure_me2b",
            "--preflight",
            str(agent_config),
            "--train-batch-size",
            str(min(32, args.count - args.valid_size)),
        ],
        check=True,
    )
    print(f"READY: {args.count} qualified tasks; {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-root", type=Path, default=Path("data/tmax_tasks/TMax-15K-Harbor"))
    parser.add_argument("--output", type=Path, default=Path("data/tmax_me2b/subset100"))
    parser.add_argument("--sandbox-env", type=Path, default=Path("data/tmax_me2b/sandbox-env.json"))
    parser.add_argument(
        "--api-key-file", type=Path, default=Path(os.environ.get("E2B_API_KEY_FILE") or "../../.secrets/e2b_api_key")
    )
    parser.add_argument("--base", default="ubuntu-22")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--valid-size", type=int, default=10)
    parser.add_argument("--terminal-bench", action="store_true", help="Train on the entire pool and test on TB2")
    parser.add_argument(
        "--pool-capacity", type=int, default=0, help="Bound temporary templates during qualification and training"
    )
    parser.add_argument("--candidates-file", type=Path, help="JSON list of eligible task names")
    parser.add_argument("--seed-subset", type=Path, help="Reuse verified, unchanged tasks from an earlier subset")
    parser.add_argument("--max-turns", type=int, default=32)
    parser.add_argument("--max-concurrent", type=int, default=4)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=400)
    args = parser.parse_args()
    if args.terminal_bench:
        args.valid_size = 0
    if (
        args.pool_capacity < 0
        or args.count <= args.valid_size
        or args.valid_size < 0
        or min(args.workers, args.attempts, args.max_turns, args.max_concurrent) < 1
    ):
        parser.error("Require count > valid-size >= 0 and positive workers/attempts")
    prepare(args)
