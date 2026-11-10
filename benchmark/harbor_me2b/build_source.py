"""Build a single-stage TB2 task from a company template, without pulling images.

Replacing FROM changes the benchmark environment. An explicit opt-in is required;
the manifest records the original base and marks the result as non-official.
"""

import argparse
import hashlib
import json
import os
import posixpath
import shlex
import shutil
import tempfile
from pathlib import Path
from string import Template as Expand

from dockerfile_parse import DockerfileParser
from me2b import Template, default_build_logger

from .local_assets import prepared_context

APT_BOOTSTRAP = """set -eu
find /etc/apt -type f \\( -name '*.list' -o -name '*.sources' \\) -exec sed -i \\
  -e 's|http://mirrors.tuna.tsinghua.edu.cn|https://deb.debian.org|g' \\
  -e 's|https://mirrors.tuna.tsinghua.edu.cn|https://deb.debian.org|g' {} +
apt-get -o Acquire::Retries=1 -o Acquire::https::Timeout=20 update
DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=1 -o Acquire::https::Timeout=20 install -y tmux
"""


TMUX_BOOTSTRAP = """set -eu
if ! command -v tmux >/dev/null 2>&1; then
    apt_options="-o Acquire::Retries=2 -o Acquire::http::Timeout=20 -o Acquire::https::Timeout=20"
    apt-get $apt_options update
    DEBIAN_FRONTEND=noninteractive apt-get $apt_options install -y --no-install-recommends tmux
fi
tmux -V
"""


def source_template(
    task: Path,
    base: str,
    ready_cmd: str | None = None,
    base_env: dict | None = None,
    persist_tmp_scripts: bool = False,
    run_env: dict | None = None,
    installed_scripts: dict | None = None,
    preinstall_tmux: bool = False,
    harness_run_env: dict | None = None,
    harness_packages: list[Path] | None = None,
):
    context, local_info = prepared_context(task)
    if harness_packages:
        # The platform cannot extract COPY archives with absolute source names.
        # Stage a separate context, leaving the benchmark's files untouched.
        staged_context = Path(tempfile.mkdtemp(prefix="harbor-harness-context-"))
        shutil.copytree(context, staged_context, dirs_exist_ok=True)
        packages_dir = staged_context / ".harbor-harness"
        packages_dir.mkdir()
        for package in harness_packages:
            if package.suffix != ".deb" or not package.is_file():
                raise ValueError("Offline harness packages must be existing .deb files")
            shutil.copyfile(package, packages_dir / package.name)
        context = staged_context
    instructions = DockerfileParser(path=str(context / "Dockerfile")).structure
    froms = [item for item in instructions if item["instruction"] == "FROM"]
    if len(froms) != 1:
        raise ValueError("Multi-stage Dockerfiles require separate stage templates")
    allowed = {"COMMENT", "FROM", "RUN", "COPY", "WORKDIR", "ENV", "ARG", "CMD", "USER"}
    for item in instructions:
        op, value = item["instruction"], item["value"]
        if op not in allowed or (op == "COPY" and value.startswith("--")):
            raise ValueError(f"Unsupported Dockerfile instruction: {op} {value}")
        if op == "CMD" and not ready_cmd:
            raise ValueError("CMD requires an explicit --ready-cmd service readiness check")
    builder = Template(file_context_path=context).from_template(base).set_user("root").set_workdir("/")
    if base == "base":
        builder = builder.run_cmd(APT_BOOTSTRAP)
    original_base = froms[0]["value"].split()[0]
    mapping = json.loads((Path(__file__).parent / "base-images.json").read_text())
    replacement = mapping.get(original_base, {})
    if replacement.get("alias") != base:
        replacement = {}
    workdir, user, variables, start_cmd = "/", "root", dict(base_env or {}), None
    pending_script = None
    installed_run = None
    for index, item in enumerate(instructions):
        op, value = item["instruction"], item["value"].replace("\\\n", " ").strip()
        if op in {"COMMENT", "FROM"}:
            continue
        if op == "RUN":
            if installed_run:
                if value != installed_run:
                    raise ValueError("Preinstalled script must be consumed by the immediately following RUN")
                installed_run = None
                continue
            command = shlex.join(json.loads(value)) if value.startswith("[") else value
            command = replacement.get("run_replacements", {}).get(command, command)
            if pending_script:
                staged, destination = pending_script
                command = (
                    f"cp -- {shlex.quote(staged)} {shlex.quote(destination)} && "
                    f"( {command} ) && rm -f -- {shlex.quote(staged)}"
                )
                pending_script = None
            if run_env:
                exports = " ".join(shlex.quote(f"{key}={val}") for key, val in sorted(run_env.items()))
                command = f"env {exports} bash -c {shlex.quote(command)}"
            builder = builder.run_cmd(command)
        elif op == "COPY":
            parts = json.loads(value) if value.startswith("[") else shlex.split(value)
            if len(parts) < 2:
                raise ValueError(f"Invalid COPY: {value}")
            if any(source.startswith("/") or ".." in Path(source).parts for source in parts[:-1]):
                raise ValueError(f"COPY source outside build context: {parts[:-1]}")
            destination = Expand(parts[-1]).safe_substitute(variables)
            if not destination.startswith("/"):
                destination = posixpath.join(workdir, destination)
            if installed_scripts and parts[0] in installed_scripts:
                if (
                    len(parts) != 2
                    or hashlib.sha256((context / parts[0]).read_bytes()).hexdigest() != installed_scripts[parts[0]]
                ):
                    raise ValueError("Preinstalled script hash does not match task source")
                following = [x for x in instructions[index + 1 :] if x["instruction"] != "COMMENT"]
                installed_run = f"bash {destination} && rm {destination}"
                if (
                    not following
                    or following[0]["instruction"] != "RUN"
                    or following[0]["value"].strip() != installed_run
                ):
                    raise ValueError("Preinstalled script must be consumed by the immediately following RUN")
                continue
            if persist_tmp_scripts and destination.startswith("/tmp/"):
                # ME2B's cached filesystem snapshots omit /tmp. Keep install scripts
                # in a persistent COPY layer, then restore their original path in the
                # SAME RUN that consumes/removes them. Never bypass platform caches.
                source = context / parts[0]
                following = [x for x in instructions[index + 1 :] if x["instruction"] != "COMMENT"]
                expected = f"bash {destination} && rm {destination}"
                if (
                    len(parts) != 2
                    or not source.is_file()
                    or not following
                    or following[0]["instruction"] != "RUN"
                    or following[0]["value"].strip() != expected
                ):
                    raise ValueError("Temporary COPY needs an immediately consumed installation script")
                staged = "/.harbor-build-scripts/" + hashlib.sha256(source.read_bytes()).hexdigest() + ".sh"
                builder = builder.make_dir("/.harbor-build-scripts").copy(parts[0], staged)
                pending_script = (staged, destination)
                continue
            for source in parts[:-1]:
                # Docker creates COPY destinations; the company SDK only moves
                # uploaded files and fails if the target directory is absent.
                is_directory = destination.endswith(("/", "/.")) or len(parts) > 2 or (context / source).is_dir()
                parent = destination if is_directory else posixpath.dirname(destination)
                builder = builder.make_dir(parent or "/")
                builder = builder.copy(source, destination)
        elif op == "WORKDIR":
            value = Expand(value).safe_substitute(variables)
            workdir = posixpath.normpath(posixpath.join(workdir, value))
            builder = builder.make_dir(workdir).set_workdir(workdir)
        elif op == "USER":
            user = value
            builder = builder.set_user(user)
        elif op in {"ENV", "ARG"}:
            parts = shlex.split(value)
            if any("=" not in part for part in parts):
                raise ValueError(f"Only key=value {op} declarations are supported: {value}")
            updates = {}
            for part in parts:
                key, val = part.split("=", 1)
                # Docker expands missing variables to an empty string.
                updates[key] = Expand(val).substitute({**variables, "PYTHONPATH": variables.get("PYTHONPATH", "")})
            variables.update(updates)
            builder = builder.set_envs(updates)
        elif op == "CMD":
            start_cmd = shlex.join(json.loads(value)) if value.startswith("[") else value
    harness_hash = None
    if preinstall_tmux:
        # Append the harness layer so all original task layers remain cacheable.
        builder = builder.set_user("root")
        if harness_packages:
            builder = builder.make_dir("/var/tmp/harbor-tmux-debs")
            fingerprints = []
            for package in sorted(harness_packages):
                if package.suffix != ".deb" or not package.is_file():
                    raise ValueError("Offline harness packages must be existing .deb files")
                fingerprints.append(hashlib.sha256(package.read_bytes()).hexdigest())
                builder = builder.copy(f".harbor-harness/{package.name}", "/var/tmp/harbor-tmux-debs/")
            command = (
                "set -eu; DEBIAN_FRONTEND=noninteractive dpkg -i /var/tmp/harbor-tmux-debs/*.deb; "
                "tmux -V; rm -rf /var/tmp/harbor-tmux-debs"
            )
            harness_hash = hashlib.sha256((command + "".join(fingerprints)).encode()).hexdigest()
        else:
            command = TMUX_BOOTSTRAP
            tool_env = harness_run_env if harness_run_env is not None else run_env
            if tool_env:
                exports = " ".join(shlex.quote(f"{key}={val}") for key, val in sorted(tool_env.items()))
                command = f"env {exports} bash -c {shlex.quote(command)}"
            harness_hash = hashlib.sha256(TMUX_BOOTSTRAP.encode()).hexdigest()
        builder = builder.run_cmd(command).set_user(user)
    if start_cmd:
        builder = builder.set_start_cmd(start_cmd, ready_cmd)
    return builder, {
        "original_base": froms[0]["value"],
        "company_base": base,
        "effective_base": replacement.get("effective_image", original_base),
        "base_substitution_reason": replacement.get("substitution_reason"),
        "workdir": workdir,
        "user": user,
        "official_environment": False,
        "prepared_context_sha256": local_info["context_sha256"] if local_info else None,
        "local_artifacts": local_info["artifacts"] if local_info else [],
        "persist_tmp_scripts": persist_tmp_scripts,
        "harness_tmux_sha256": harness_hash,
        "build_run_env": run_env or {},
        "preinstalled_scripts": installed_scripts or {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("--base", default="base")
    parser.add_argument("--alias", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ready-cmd")
    parser.add_argument("--preinstall-tmux", action="store_true", help="Append a cached, verified tmux harness layer")
    parser.add_argument("--allow-base-substitution", action="store_true", required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    entry = manifest[args.task.name]
    builder, info = source_template(args.task, args.base, args.ready_cmd, preinstall_tmux=args.preinstall_tmux)
    print(json.dumps(info, indent=2), flush=True)
    result = Template.build(
        builder,
        alias=args.alias,
        api_key=os.environ["E2B_API_KEY"],
        skip_cache=False,
        cpu_count=entry["cpus"],
        memory_mb=entry["memory_mb"],
        on_build_logs=default_build_logger(),
    )
    entry.update(info)
    entry["template"] = args.alias
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
