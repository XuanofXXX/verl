"""Build a reusable Ubuntu development base containing only TMax's common dependencies."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

from me2b import Sandbox
from me2b.api.client.api.templates import get_templates
from me2b.api.client_sync import get_api_client
from me2b.connection_config import ConnectionConfig

from harbor_me2b.build_source import source_template
from harbor_me2b.build_training import cached_build
from harbor_me2b.training_worker import load_credentials


def build_base(args):
    load_credentials()
    source = args.task.resolve() / "environment"
    script = source / "base_install.sh"
    sha = hashlib.sha256(script.read_bytes()).hexdigest()
    dockerfile = (source / "Dockerfile").read_text()
    marker = "RUN bash /tmp/base_install.sh && rm /tmp/base_install.sh\n"
    before, separator, _ = dockerfile.partition(marker)
    if not separator or not before.startswith("FROM ubuntu:22.04\n"):
        raise ValueError("Expected the common Ubuntu 22.04 installation prefix")
    prefix = before + separator
    alias = "ubuntu-22-devtools-" + sha[:8]
    key = os.environ["E2B_API_KEY"]
    env = json.loads(args.build_env.read_text())
    manifest = args.output / "manifest.json"
    if manifest.exists():
        info = json.loads(manifest.read_text())
        if (info["script_sha256"], info["dockerfile_prefix"], info["build_run_env"]) != (sha, prefix, env):
            raise ValueError("Shared base inputs changed; use a separate output and alias")
    else:
        client = get_api_client(ConnectionConfig(api_key=key), require_api_key=True, require_access_token=False)
        response = get_templates.sync_detailed(client=client)
        if not isinstance(response.parsed, list):
            raise RuntimeError("Could not query existing team templates")
        if any(alias in row.to_dict().get("aliases", []) for row in response.parsed):
            raise ValueError(f"Inspect existing template {alias} before adopting it without a local manifest")
        context = args.output / "environment"
        context.mkdir(parents=True, exist_ok=True)
        (context / "Dockerfile").write_text(prefix)
        shutil.copy2(script, context / "base_install.sh")
        base = Sandbox.create("ubuntu-22", api_key=key, timeout=120)
        try:
            path = base.commands.run("printf '%s' \"$PATH\"", user="root").stdout
        finally:
            base.kill()
        builder, info = source_template(
            args.output, "ubuntu-22", base_env={"PATH": path}, persist_tmp_scripts=True, run_env=env
        )
        with (args.output / "build.log").open("w") as log:
            result = cached_build(
                builder,
                attempts=3,
                alias=alias,
                api_key=key,
                cpu_count=1,
                memory_mb=2048,
                on_build_logs=lambda entry: (log.write(str(entry) + "\n"), log.flush()),
            )
        info.update(
            alias=alias,
            template=result.template_id,
            build_id=result.build_id,
            script_sha256=sha,
            dockerfile_prefix=prefix,
        )
        manifest.write_text(json.dumps(info, indent=2) + "\n")
    sandbox = Sandbox.create(info["template"], api_key=key, timeout=120)
    try:
        result = sandbox.commands.run(
            "set -eu; test ! -e /app/fixtures; test ! -e /tests/test.sh; "
            "test ! -e /solution/solve.sh; test ! -e /tmp/base_install.sh; "
            "python3 -c 'import torch,scipy,pandas,pytest; print(torch.__version__)'; "
            '. /etc/os-release; test "$ID:$VERSION_ID" = ubuntu:22.04',
            user="root",
            timeout=45,
        )
        info.update(verified=True, probe_stdout=result.stdout)
        manifest.write_text(json.dumps(info, indent=2) + "\n")
    finally:
        sandbox.kill()
    print(f"Ready: {alias} ({info['template']}); {manifest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, default=Path("data/tmax_tasks/TMax-15K-Harbor/task_000000_c19dda5b"))
    parser.add_argument("--output", type=Path, default=Path("data/tmax_me2b/shared-base"))
    parser.add_argument("--build-env", type=Path, default=Path("data/tmax_me2b/sandbox-env.json"))
    build_base(parser.parse_args())
