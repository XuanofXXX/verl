"""Copy a prepared Harbor job and select the host-side mini harness."""

import argparse
import json
from pathlib import Path

from harbor.models.job.config import JobConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job-name", required=True)
    parser.add_argument("--task", action="append", help="Exact task directory name; repeat to select multiple")
    parser.add_argument("--api-base", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="openai/qwen35-35b-a3b")
    parser.add_argument("--mode", choices=["text", "tool"], default="text")
    parser.add_argument("--sandbox-proxy", help="Reachable FROM the sandbox; preserve source config when omitted")
    args = parser.parse_args()
    config = json.loads(args.source_config.read_text())
    if args.task:
        requested = set(args.task)
        selected = [task for task in config["tasks"] if Path(task["path"]).name in requested]
        missing = requested - {Path(task["path"]).name for task in selected}
        if missing:
            parser.error(f"Unknown tasks: {sorted(missing)}")
        config["tasks"] = selected
    config["job_name"] = args.job_name
    config["jobs_dir"] = str((args.output.parent / "jobs").resolve())
    config["agents"] = [
        {
            "import_path": "harbor_me2b.mini_swe_agent:HostMiniSweAgent",
            "model_name": args.model,
            "kwargs": {
                "api_base": args.api_base,
                "mode": args.mode,
                "step_limit": 200,
                "command_timeout": 120,
                "model_timeout": 180,
                "max_tokens": 4096,
            },
        }
    ]
    # mini uses independent shell calls; it does not require a tmux session.
    config["environment"].setdefault("kwargs", {})["ensure_tmux"] = False
    if args.sandbox_proxy:
        config["environment"].setdefault("env", {}).update(
            https_proxy=args.sandbox_proxy,
            HTTPS_PROXY=args.sandbox_proxy,
        )
    JobConfig.model_validate(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite an existing run configuration.
    with args.output.open("x") as output:
        json.dump(config, output, indent=2)
        output.write("\n")
    print(f"Wrote {args.output}: {len(config['tasks'])} tasks, mini {args.mode} mode")
    print("Sandbox proxy and network preflight are inherited; check reachability before launching.")


if __name__ == "__main__":
    main()
