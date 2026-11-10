"""Build original base images through a registry mirror, preserving layer caches."""

import argparse
import json
import os
from pathlib import Path

from me2b import Sandbox, Template

IMAGES = [
    "python:3.13-slim-bookworm",
    "python:3.10-slim-bookworm",
    "python:3.11-slim",
    "python:3.11",
    "debian:13.0-slim",
    "debian:bookworm-slim",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", default="docker.1ms.run/library")
    parser.add_argument("--image", choices=IMAGES, action="append")
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "runs/all-templates/bases")
    args = parser.parse_args()
    key = os.environ["E2B_API_KEY"]
    args.output.mkdir(parents=True, exist_ok=True)
    for original in args.image or IMAGES:
        alias = "tb2-base-" + original.replace(":", "-").replace(".", "-")
        image = args.registry.rstrip("/") + "/" + original
        report = {
            "original_image": original,
            "source_image": image,
            "alias": alias,
            "skip_cache": False,
            "validation_status": "digest equivalence not yet verified",
        }
        print(f"{original}: building {alias}", flush=True)
        try:
            with (args.output / (alias + ".log")).open("w") as log:

                def on_log(entry):
                    log.write(str(entry) + "\n")
                    log.flush()

                result = Template.build(
                    Template().from_image(image),
                    alias=alias,
                    api_key=key,
                    cpu_count=2,
                    memory_mb=2048,
                    skip_cache=False,
                    on_build_logs=on_log,
                )
            report.update(template_id=result.template_id, build_id=result.build_id, status="built")
            sandbox = Sandbox.create(result.template_id, api_key=key, timeout=120)
            try:
                check = "set -eu; "
                if original == "debian:bookworm-slim":
                    check += '. /etc/os-release; test "$ID:$VERSION_ID" = debian:12; '
                probe = sandbox.commands.run(
                    check + "cat /etc/os-release; if command -v python; then python --version; fi; dpkg --audit",
                    user="root",
                    timeout=30,
                )
                report.update(status="success", runtime_probe=probe.stdout)
            finally:
                sandbox.kill()
        except Exception as exc:
            report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        (args.output / (alias + ".json")).write_text(json.dumps(report, indent=2) + "\n")
        print(f"{original}: {report['status']} {report.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
