"""Build every task whose original base template is ready; retain platform caches."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .build_ubuntu_batch import build_one

ROOT = Path(__file__).parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/all-templates/tasks")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    inventory = json.loads((ROOT / "runs/all-templates/team-templates.json").read_text())
    ready = {alias for x in inventory if x["buildStatus"] == "ready" for alias in x["aliases"]}
    mapping = json.loads((ROOT / "base-images.json").read_text())
    mapping["ubuntu:24.04"] = {"alias": "ubuntu_24"}
    bases = json.loads((ROOT / "runs/qwen35-tb2/required_bases.json").read_text())
    resources = json.loads((ROOT / "runs/qwen35-tb2/templates.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = []
    for original, names in bases.items():
        alias = mapping[original]["alias"]
        effective = mapping[original].get("effective_image", original)
        if alias not in ready:
            print(f"{original}: base not ready; blocked {len(names)} tasks", flush=True)
            continue
        # Check distro and interpreter family, keeping task sources unchanged.
        check = "set -eu; . /etc/os-release; "
        if effective == "ubuntu:24.04":
            check += 'test "$ID:$VERSION_ID" = ubuntu:24.04; '
        elif "bookworm" in effective:
            check += 'test "$ID:$VERSION_ID" = debian:12; '
        elif effective.startswith("debian:"):
            version = "13" if "13.0" in effective else "11"
            check += f'test "$ID:$VERSION_ID" = debian:{version}; '
        if original.startswith("python:"):
            version = original.split(":")[1].split("-")[0]
            check += f"python -c 'import sys; assert sys.version_info[:2] == {tuple(map(int, version.split('.')))}'; "
        check += "cat /etc/os-release; dpkg --audit; pwd; nproc; df -BM /"
        for name in names:
            jobs.append(
                (
                    name,
                    resources[name],
                    alias,
                    args.output,
                    "tb2-u24" if original == "ubuntu:24.04" else "tb2-task",
                    check,
                )
            )
    print(f"Processing {len(jobs)} tasks; successful existing reports will be reused", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda job: build_one(*job), jobs))


if __name__ == "__main__":
    main()
