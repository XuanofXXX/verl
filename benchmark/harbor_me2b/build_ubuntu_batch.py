"""Build Ubuntu task candidates; keep results separate from the evaluation map."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from me2b import Sandbox, Template

from .build_source import source_template

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).parent / "runs" / "ubuntu-batch"


def build_one(name, resources, base, output_dir, alias_prefix, probe_cmd=None, harness_run_env=None):
    if (output_dir / "halt.json").exists():
        print(f"{name}: halted before submission", flush=True)
        return
    output = output_dir / f"{name}.json"
    previous = json.loads(output.read_text()) if output.exists() else {}
    report = {
        "task": name,
        "alias": f"{alias_prefix}-{name}".replace(".", "-"),
        "official_environment": False,
        "validation_status": "pending runtime and resource checks",
        "requested_resources": resources,
    }
    try:
        ready_cmd = None
        if name == "install-windows-3.11":
            # Check the services present in the original supervisor config.
            ready_cmd = (
                'python3 -c "import socket, pathlib; '
                "[socket.create_connection(('127.0.0.1', p), 2).close() for p in (80, 8080, 8081, 5902)]; "
                "assert pathlib.Path('/tmp/pulseaudio.socket').exists()\""
            )
        builder, info = source_template(
            ROOT / "benchmark" / "terminal-bench-2" / name,
            base,
            ready_cmd,
            preinstall_tmux=True,
            harness_run_env=harness_run_env,
        )
        report.update(info)
        if (
            previous.get("status") == "success"
            and previous.get("company_base") == base
            and previous.get("prepared_context_sha256") == info.get("prepared_context_sha256")
            and previous.get("harness_tmux_sha256") == info["harness_tmux_sha256"]
        ):
            print(f"{name}: already built", flush=True)
            return
        print(f"{name}: building", flush=True)
        with (output_dir / f"{name}.log").open("w") as log:

            def on_log(entry):
                log.write(str(entry) + "\n")
                log.flush()

            result = Template.build(
                builder,
                alias=report["alias"],
                api_key=os.environ["E2B_API_KEY"],
                skip_cache=False,
                cpu_count=resources["cpus"],
                memory_mb=resources["memory_mb"],
                on_build_logs=on_log,
            )
        report.update(status="success", template_id=result.template_id, build_id=result.build_id)
        sandbox = Sandbox.create(report["alias"], api_key=os.environ["E2B_API_KEY"], timeout=120)
        try:
            probe = sandbox.commands.run(
                probe_cmd
                or (
                    '. /etc/os-release; test "$VERSION_ID" = 24.04 && '
                    "dpkg --audit && pwd && nproc && free -m && df -BM /"
                ),
                user="root",
                cwd=info["workdir"],
                timeout=30,
            )
            tmux_probe = sandbox.commands.run("tmux -V", user=info["user"], cwd=info["workdir"], timeout=30)
            report["tmux_probe"] = {"exit_code": tmux_probe.exit_code, "stdout": tmux_probe.stdout}
            if tmux_probe.exit_code:
                raise RuntimeError("Template tmux runtime check failed")
            report["runtime_probe"] = {"exit_code": probe.exit_code, "stdout": probe.stdout}
            report["validation_status"] = "basic runtime passed; task content and resource equivalence pending"
        finally:
            sandbox.kill()
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{name}: {report['status']} {report.get('error', '')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Verified company template alias")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alias-prefix", required=True)
    args = parser.parse_args()
    if (args.output / "halt.json").exists():
        raise ValueError("Batch halted: inspect halt.json and verify the base before rebuilding")
    # Check credentials before creating any resources.
    if not os.environ.get("E2B_API_KEY"):
        raise ValueError("Set E2B_API_KEY")
    args.output.mkdir(parents=True, exist_ok=True)
    source = OUTPUT.parent / "qwen35-tb2"
    names = json.loads((source / "required_bases.json").read_text())["ubuntu:24.04"]
    resources = json.loads((source / "templates.json").read_text())
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda name: build_one(name, resources[name], args.base, args.output, args.alias_prefix), names))


if __name__ == "__main__":
    main()
