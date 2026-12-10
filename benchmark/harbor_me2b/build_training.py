"""Build TMax Ubuntu 22.04 task templates; retain caches and record exact task hashes."""

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import tomllib
from dockerfile_parse import DockerfileParser
from me2b import Sandbox, Template
from me2b.exceptions import BuildException
from me2b.template.logger import LogEntry
from me2b.template.types import BuildInfo

from examples.tmax.tasks import discover_tasks, inspect_task
from harbor_me2b.build_source import source_template
from harbor_me2b.training_worker import load_credentials


def cached_build(builder, *, attempts, **kwargs):
    for attempt in range(attempts):
        submitted = None
        logger = kwargs.get("on_build_logs")

        def capture(entry, logger=logger):
            nonlocal submitted
            match = re.search(r"Template created with ID: (\S+), Build ID: (\S+)", entry.message)
            if match:
                submitted = BuildInfo(alias=kwargs["alias"], template_id=match[1], build_id=match[2])
            if logger:
                logger(entry)

        try:
            try:
                return Template.build(builder, skip_cache=False, **(kwargs | {"on_build_logs": capture}))
            except httpx.TransportError:
                if submitted is None:
                    raise
                # A disconnected log poll does not mean the remote build failed.
                # Resume the same build instead of cancelling it by resubmitting.
                offset, failures = 0, 0
                while True:
                    time.sleep(3)
                    try:
                        status = Template.get_build_status(submitted, logs_offset=offset, api_key=kwargs.get("api_key"))
                        failures = 0
                    except httpx.TransportError:
                        failures += 1
                        if failures >= attempts:
                            raise
                        continue
                    offset += len(status.log_entries)
                    for entry in status.log_entries:
                        if logger:
                            logger(LogEntry(timestamp=entry.timestamp, level=entry.level.value, message=entry.message))
                    if status.status.value == "ready":
                        return submitted
                    if status.status.value == "error":
                        raise BuildException(status.reason.message if status.reason else "Build failed") from None
        except Exception as exc:
            message = str(exc).lower()
            transient = any(
                word in message
                for word in (
                    "timeout",
                    "timed out",
                    "connection reset",
                    "connection refused",
                    "temporary failure",
                    "failed to fetch",
                    "network",
                    "tls",
                    "unexpected eof",
                    "disconnected",
                )
            )
            if not transient or attempt + 1 == attempts:
                raise
            print(f"{kwargs['alias']}: transient build failure, retry {attempt + 2}/{attempts} with cache", flush=True)
            time.sleep(min(5 * (attempt + 1), 30))


def probe_base(alias, key):
    base = Sandbox.create(alias, api_key=key, timeout=120, request_timeout=30)
    try:
        base.commands.run(
            'set -eu; . /etc/os-release; test "$ID:$VERSION_ID" = ubuntu:22.04; dpkg --audit', user="root"
        )
        base_env = {"PATH": base.commands.run("printf '%s' \"$PATH\"", user="root").stdout}
    finally:
        base.kill()
    return base_env


def task_recipe(task, base, shared):
    _, digest = inspect_task(task)
    config = tomllib.loads((task / "task.toml").read_text())["environment"]
    instructions = DockerfileParser(path=str(task / "environment/Dockerfile")).structure
    bases = [x["value"] for x in instructions if x["instruction"] == "FROM"]
    if bases != ["ubuntu:22.04"]:
        raise ValueError(f"Requires a separate base adapter: {bases}")
    if any((task / "environment").glob("*compose*.y*ml")):
        raise ValueError("ME2B does not support Compose")
    if config.get("gpus", 0):
        raise ValueError("GPU task templates are not supported")
    inherited = (
        shared
        if shared and (task / "environment/Dockerfile").read_text().startswith(shared["dockerfile_prefix"])
        else None
    )
    effective_base = inherited["alias"] if inherited else base
    installed = {"base_install.sh": inherited["script_sha256"]} if inherited else {}
    return digest, config, inherited, effective_base, installed


def build_task(task, recipe, base_env, run_env, alias, key, attempts, log_path, on_log=None):
    digest, config, inherited, effective_base, installed = recipe
    builder, info = source_template(
        task,
        effective_base,
        base_env=base_env,
        persist_tmp_scripts=True,
        run_env=run_env,
        installed_scripts=installed,
    )
    with log_path.open("w") as log:

        def record(entry):
            log.write(str(entry) + "\n")
            log.flush()
            if on_log:
                on_log(entry)

        result = cached_build(
            builder,
            attempts=attempts,
            alias=alias,
            api_key=key,
            cpu_count=config.get("cpus", 1),
            memory_mb=config.get("memory_mb", 2048),
            on_build_logs=record,
        )
    return dict(
        info,
        task=task.name,
        build_id=result.build_id,
        status="success",
        template=result.template_id,
        task_sha256=digest,
        docker_image=config.get("docker_image"),
        alias=alias,
        cpus=config.get("cpus", 1),
        memory_mb=config.get("memory_mb", 2048),
        shared_base_template=inherited["template"] if inherited else None,
    )


def build(args):
    load_credentials()
    key = os.environ["E2B_API_KEY"]
    run_env_path = getattr(args, "build_env", None)
    run_env = json.loads(run_env_path.read_text()) if run_env_path else {}
    shared_path = getattr(args, "shared_base", None)
    shared = json.loads(shared_path.read_text()) if shared_path and shared_path.exists() else None
    if shared and not shared.get("verified"):
        raise ValueError("Shared install base must pass an isolated sandbox probe first")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.build_base:
        with (args.output / "base.log").open("w") as log:
            cached_build(
                Template().from_image("docker.1ms.run/library/ubuntu:22.04"),
                attempts=args.attempts,
                alias=args.base,
                api_key=key,
                cpu_count=1,
                memory_mb=2048,
                on_build_logs=lambda entry: (log.write(str(entry) + "\n"), log.flush()),
            )
    print(f"Reusing base {args.base}; platform caches enabled", flush=True)
    base_env = probe_base(args.base, key)
    tasks = discover_tasks(args.tasks_root)[: args.limit]
    if not tasks or len({p.name for p in tasks}) != len(tasks):
        raise ValueError("Need nonempty tasks with unique directory names")

    def one(task):
        report_path = args.output / f"{task.name}.json"
        report = {"task": task.name, "status": "failed"}
        try:
            recipe = task_recipe(task, args.base, shared)
            digest, _, inherited, effective_base, _ = recipe
            if report_path.exists():
                previous = json.loads(report_path.read_text())
                if (
                    previous.get("status") == "success"
                    and previous.get("task_sha256") == digest
                    and previous.get("company_base") == effective_base
                    and previous.get("build_run_env", {}) == run_env
                    and previous.get("shared_base_template") == (inherited["template"] if inherited else None)
                ):
                    return previous
            build_digest = hashlib.sha256(
                json.dumps([digest, effective_base, run_env], sort_keys=True).encode()
            ).hexdigest()
            alias = f"tmax-{build_digest[:24]}" if run_env else f"tmax-{digest[:24]}"
            report = build_task(
                task, recipe, base_env, run_env, alias, key, args.attempts, args.output / f"{task.name}.log"
            )
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(f"{task.name}: {report['status']}", flush=True)
        return report

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        reports = list(pool.map(one, tasks))
    mapping = {r["task"]: r for r in reports if r["status"] == "success"}
    (args.output / "templates.json").write_text(json.dumps(mapping, indent=2) + "\n")
    print(f"Ready: {len(mapping)}/{len(tasks)}; {args.output / 'templates.json'}", flush=True)
    if len(mapping) != len(tasks):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/tmax_me2b/templates"))
    parser.add_argument("--base", default="ubuntu-22", help="Reusable platform base alias (not a task-specific prefix)")
    parser.add_argument("--build-base", action="store_true")
    parser.add_argument("--build-env", type=Path, help="Non-sensitive JSON environment for build RUN commands only")
    parser.add_argument("--shared-base", type=Path, help="Verified common-install base manifest")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--attempts", type=int, default=3, help="Retry transient build/network failures, keeping caches"
    )
    parser.add_argument("--limit", type=int, default=32)
    args = parser.parse_args()
    if min(args.workers, args.limit, args.attempts) < 1:
        parser.error("workers, limit and attempts must be positive")
    build(args)
