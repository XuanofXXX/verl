"""Inventory all local TB2 tasks and prepare a local-model Harbor job config."""

import argparse
import json
from pathlib import Path

import tomllib
from dockerfile_parse import DockerfileParser
from harbor.models.job.config import JobConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-root", type=Path, default=Path(__file__).resolve().parents[1] / "terminal-bench-2")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="qwen35-35b-a3b")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = sorted(args.task_root.resolve().glob("*/task.toml"))
    if not tasks:
        raise ValueError("No tasks found")
    manifest_path = args.output.resolve() / "templates.json"
    existing = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest = {}
    required_bases = {}
    max_lifetime = 0
    for path in tasks:
        config = tomllib.loads(path.read_text())
        environment = config["environment"]
        name = path.parent.name
        dockerfile = path.parent / "environment" / "Dockerfile"
        if dockerfile.exists():
            for instruction in DockerfileParser(path=str(dockerfile)).structure:
                if instruction["instruction"] == "FROM":
                    base = instruction["value"].split()[0]
                    required_bases.setdefault(base, set()).add(name)
        entry = {
            "docker_image": environment.get("docker_image"),
            "cpus": environment.get("cpus"),
            "memory_mb": environment.get("memory_mb"),
            "storage_mb": environment.get("storage_mb"),
            "template": None,
        }
        if name in existing and existing[name].get("docker_image") == entry["docker_image"]:
            entry.update(existing[name])
        manifest[name] = entry
        max_lifetime = max(
            max_lifetime,
            config.get("agent", {}).get("timeout_sec", 3600) + config.get("verifier", {}).get("timeout_sec", 900) + 600,
        )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    (args.output / "required_bases.json").write_text(
        json.dumps({name: sorted(tasks) for name, tasks in sorted(required_bases.items())}, indent=2) + "\n"
    )
    job = JobConfig.model_validate(
        {
            "job_name": "tb2-qwen35-35b-a3b",
            "jobs_dir": str(args.output.resolve() / "jobs"),
            "n_attempts": 1,
            "n_concurrent_trials": 2,
            "retry": {"max_retries": 0},
            "environment": {
                "import_path": "harbor_me2b:Me2BEnvironment",
                "kwargs": {
                    "template_map": str(manifest_path),
                    "sandbox_timeout": min(3600, int(max_lifetime)),
                    "ensure_tmux": True,
                },
            },
            "agents": [
                {
                    "name": "terminus-2",
                    "model_name": "openai/" + args.model,
                    "kwargs": {
                        "api_base": args.api_base,
                        "model_info": {
                            "max_input_tokens": 32768,
                            "max_output_tokens": 8192,
                            "input_cost_per_token": 0,
                            "output_cost_per_token": 0,
                        },
                    },
                }
            ],
            "tasks": [{"path": str(path.parent)} for path in tasks],
        }
    )
    (args.output / "job.json").write_text(job.model_dump_json(indent=2) + "\n")
    missing = [name for name, entry in manifest.items() if not entry["template"]]
    print(
        json.dumps(
            {"tasks": len(tasks), "templates_missing": len(missing), "job_config": str(args.output / "job.json")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
