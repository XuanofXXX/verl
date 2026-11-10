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
"""Probe this node's local sandbox capabilities without starting containers or training."""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def check(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        return {"ok": result.returncode == 0, "exit_code": result.returncode}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error_type": type(exc).__name__}


def probe():
    tools = {
        name: shutil.which(name)
        for name in ("docker", "podman", "apptainer", "singularity", "unshare", "newuidmap", "newgidmap")
    }
    sockets = [Path("/var/run/docker.sock"), Path("/run/docker.sock"), Path(f"/run/user/{os.getuid()}/docker.sock")]
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "This execution node only; does not imply Hope worker capabilities",
        "tools": tools,
        "docker_sockets": [str(path) for path in sockets if path.is_socket()],
        "docker_host_configured": bool(os.environ.get("DOCKER_HOST")),
        "dev_fuse_exists": Path("/dev/fuse").exists(),
        "harbor_installed": importlib.util.find_spec("harbor") is not None,
    }
    # Avoid dumping environment variables or docker-info details containing credentials.
    report["docker_daemon"] = check(["docker", "info", "--format", "{{.ServerVersion}}"])
    report["docker_compose"] = check(["docker", "compose", "version"])
    report["namespaces"] = {
        "user": check(["unshare", "-Ur", "true"]),
        "mount": check(["unshare", "-Ur", "-m", "true"]),
        "pid": check(["unshare", "-Ur", "-p", "-f", "true"]),
        "network": check(["unshare", "-Ur", "-n", "true"]),
    }
    report["docker_backend_ready"] = all(
        (report["harbor_installed"], report["docker_daemon"]["ok"], report["docker_compose"]["ok"])
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-docker", action="store_true")
    args = parser.parse_args()
    report = probe()
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    if args.require_docker and not report["docker_backend_ready"]:
        raise SystemExit("TMax requires Harbor, a reachable Docker daemon and Compose on this worker; see probe report")
