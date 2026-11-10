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
"""CPU-only Docker smoke checks; does not start model serving or GPU training."""

import argparse
import asyncio
import json
from pathlib import Path

from examples.tmax.sandbox import HarborSandbox
from examples.tmax.tasks import discover_tasks, inspect_task


async def check(task_dir, log_dir, **sandbox_options):
    report = {"no_op": None, "oracle": None}
    try:
        _, digest = inspect_task(task_dir)
        report["task_sha256"] = digest
        if sandbox_options.get("template_map"):
            entry = json.loads(Path(sandbox_options["template_map"]).read_text()).get(task_dir.name, {})
            report["template"] = entry.get("template")
        for mode in ("no_op", "oracle"):
            if mode == "oracle" and not (task_dir / "solution/solve.sh").is_file():
                continue
            env = HarborSandbox(task_dir, digest, log_dir, **sandbox_options)
            try:
                await env.start()
                if mode == "oracle":
                    await env.environment.upload_dir(source_dir=task_dir / "solution", target_dir="/solution")
                    result = await env.environment.exec("bash /solution/solve.sh", timeout_sec=600)
                    if result.return_code:
                        raise RuntimeError(f"Oracle exited with status {result.return_code}")
                report[mode] = await env.verify()
                report[f"{mode}_trial"] = str(env.paths.trial_dir)
            finally:
                await env.close()
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
    return report


async def qualify(tasks_root, report_path, log_dir, limit=None, **sandbox_options):
    tasks = discover_tasks(tasks_root)
    if not tasks:
        raise ValueError("No Harbor tasks found")
    if sandbox_options.get("template_map"):
        templates = json.loads(Path(sandbox_options["template_map"]).read_text())
        tasks = [task for task in tasks if templates.get(task.name, {}).get("template")]
        if not tasks:
            raise ValueError("No tasks have prepared templates")
    reports = {}
    for task in tasks[:limit]:
        reports[str(task)] = await check(task, log_dir, **sandbox_options)
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(reports, indent=2))
        print(task.name, json.dumps(reports[str(task)]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-root", required=True)
    parser.add_argument("--report", default="data/tmax/qualification.json")
    parser.add_argument("--log-dir", default="output/tmax_qualification")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--backend", choices=("docker", "me2b"), default="docker")
    parser.add_argument("--template-map")
    parser.add_argument("--allow-adapted-environment", action="store_true")
    parser.add_argument("--sandbox-env", type=Path, help="JSON environment variables passed only into the sandbox")
    args = parser.parse_args()
    if args.backend == "me2b":
        from harbor_me2b.training_worker import load_credentials

        load_credentials()
    asyncio.run(
        qualify(
            args.tasks_root,
            args.report,
            args.log_dir,
            args.limit,
            backend=args.backend,
            template_map=args.template_map,
            allow_adapted_environment=args.allow_adapted_environment,
            persistent_env=json.loads(args.sandbox_env.read_text()) if args.sandbox_env else None,
        )
    )
