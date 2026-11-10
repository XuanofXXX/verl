"""Prepare upload-only build contexts without editing the benchmark sources.

Run with the existing .venv-harbor interpreter. Downloads use curl and the
caller's proxy environment. HF_ENDPOINT controls raw HF download URLs here.
"""

import argparse
import hashlib
import json
import os
import runpy
import shlex
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = ROOT.parent / "terminal-bench-2"
CACHE = ROOT / ".local-assets"
NAMES = (
    "install-windows-3.11",
    "query-optimize",
    "train-fasttext",
    "reshard-c4-data",
    "financial-document-processor",
    "fix-git",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hash(path):
    digest = hashlib.sha256()
    for item in sorted(path.rglob("*")):
        if item.is_file():
            digest.update(str(item.relative_to(path)).encode() + b"\0")
            digest.update(str(item.stat().st_mode & 0o777).encode() + b"\0")
            digest.update(sha256(item).encode())
    return digest.hexdigest()


def prepared_context(task):
    """Fail closed if source or prepared files changed after preparation."""
    directory = CACHE / task.name
    report = directory / "manifest.json"
    if not report.exists():
        return task.resolve() / "environment", None
    info = json.loads(report.read_text())
    context = directory / "environment"
    if tree_hash(task / "environment") != info["source_sha256"]:
        raise ValueError(f"{task.name}: source changed; rerun harbor_me2b.local_assets --task {task.name}")
    if tree_hash(context) != info["context_sha256"]:
        raise ValueError(f"{task.name}: prepared context checksum mismatch; prepare again")
    return context, info


def download(url, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    receipt = target.with_name(target.name + ".download.json")
    if target.exists() and receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["url"] == url and sha256(target) == previous["sha256"]:
            return previous
    temporary = target.with_name(target.name + ".part")
    subprocess.run(
        [
            "curl",
            "--fail",
            "--location",
            "--retry",
            "3",
            "--connect-timeout",
            "30",
            "--max-time",
            "1800",
            "--output",
            str(temporary),
            url,
        ],
        check=True,
    )
    if not temporary.stat().st_size:
        raise ValueError(f"Empty download: {url}")
    temporary.replace(target)
    info = {"url": url, "sha256": sha256(target), "bytes": target.stat().st_size}
    receipt.write_text(json.dumps(info, indent=2) + "\n")
    return info


def registry_json(url, token=None):
    args = [
        "curl",
        "-fsSL",
        "--retry",
        "3",
        "--connect-timeout",
        "30",
        "--max-time",
        "120",
        "-H",
        "Accept: application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, "
        "application/vnd.docker.distribution.manifest.list.v2+json, "
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
    if token:
        args += ["-H", f"Authorization: Bearer {token}"]
    return json.loads(subprocess.check_output(args + [url]))


def uv_binaries(version, context):
    """Extract only /uv and /uvx from the original linux/amd64 OCI image."""
    directory = CACHE / "downloads" / f"uv-{version}"
    directory.mkdir(parents=True, exist_ok=True)
    receipt = directory / "image.json"
    if receipt.exists():
        info = json.loads(receipt.read_text())
        valid = all(
            (directory / name).exists() and sha256(directory / name) == info["files"][name] for name in ("uv", "uvx")
        )
    else:
        valid = False
    if not valid:
        token = registry_json("https://ghcr.io/token?scope=repository:astral-sh/uv:pull")["token"]
        base = "https://ghcr.io/v2/astral-sh/uv"
        index = registry_json(f"{base}/manifests/{version}", token)
        descriptor = next(
            x
            for x in index["manifests"]
            if x.get("platform", {}).get("os") == "linux" and x["platform"].get("architecture") == "amd64"
        )
        manifest = registry_json(f"{base}/manifests/{descriptor['digest']}", token)
        found = set()
        for layer in manifest["layers"]:
            archive = directory / "layer.tar.gz"
            subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "--retry",
                    "3",
                    "--connect-timeout",
                    "30",
                    "--max-time",
                    "600",
                    "-H",
                    f"Authorization: Bearer {token}",
                    "-o",
                    str(archive),
                    f"{base}/blobs/{layer['digest']}",
                ],
                check=True,
            )
            if "sha256:" + sha256(archive) != layer["digest"]:
                raise ValueError("OCI layer digest mismatch")
            with tarfile.open(archive) as tar:
                for member in tar:
                    name = member.name.removeprefix("./").lstrip("/")
                    if name in ("uv", "uvx") and member.isfile():
                        with tar.extractfile(member) as src, (directory / name).open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        (directory / name).chmod(0o755)
                        found.add(name)
            archive.unlink()
        if found != {"uv", "uvx"}:
            raise ValueError("uv image does not contain both binaries")
        info = {
            "image": f"ghcr.io/astral-sh/uv:{version}",
            "platform": "linux/amd64",
            "manifest_digest": descriptor["digest"],
            "files": {name: sha256(directory / name) for name in sorted(found)},
        }
        receipt.write_text(json.dumps(info, indent=2) + "\n")
    for name in ("uv", "uvx"):
        shutil.copy2(directory / name, context / name)
    return info


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Expected exactly one original instruction: {old}")
    return text.replace(old, new, 1)


def prepare(name, git_source=None, refresh=False):
    source = TASKS / name / "environment"
    directory = CACHE / name
    if not refresh and (directory / "manifest.json").exists():
        try:
            _, report = prepared_context(TASKS / name)
            print(f"{name}: verified existing local context", flush=True)
            return report
        except ValueError:
            pass
    directory.mkdir(parents=True, exist_ok=True)
    # Build into a staging directory; never expose a half-prepared context.
    context = directory / "staging"
    if context.exists():
        shutil.rmtree(context)
    context.mkdir()
    original = (source / "Dockerfile").read_text()
    dockerfile = original
    artifacts = []
    if name != "financial-document-processor":
        shutil.copytree(source, context, dirs_exist_ok=True)
    hf = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

    if name == "install-windows-3.11":
        image = context / "isos/win311.img"
        if not image.is_file() or image.stat().st_size == 0:
            raise ValueError("Place win311.img in the original environment/isos directory first")
        dockerfile = replace_once(
            dockerfile,
            "RUN wget -O /app/isos/win311.img https://archive.org/download/win311_202508/win311.img",
            "# Local win311.img is included by the existing COPY isos/ instruction.",
        )
        artifacts.append({"source": "user-provided isos/win311.img", "sha256": sha256(image)})
    elif name in ("query-optimize", "train-fasttext"):
        for line in original.splitlines():
            if not line.startswith(("RUN curl ", "RUN wget ")):
                continue
            words = shlex.split(line)
            url = words[-1]
            filename = "oewn.sqlite" if name == "query-optimize" else url.rsplit("/", 1)[-1]
            target = CACHE / "downloads" / filename
            info = download(url.replace("https://huggingface.co", hf), target)
            artifacts.append({**info, "original_url": url})
            shutil.copy2(target, context / filename)
            destination = "/app/oewn.sqlite" if name == "query-optimize" else "/app/data/" + filename
            dockerfile = replace_once(dockerfile, line, f"COPY {filename} {destination}")
    elif name == "reshard-c4-data":
        artifacts.append(uv_binaries("0.8.15", context))
        dockerfile = replace_once(
            dockerfile,
            "COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /uvx /bin/",
            "COPY uv uvx /bin/\nRUN chmod 755 /bin/uv /bin/uvx",
        )
        target = CACHE / "downloads/c4-train.00000-of-01024.json.gz"
        artifacts.append(download(hf + "/datasets/allenai/c4/resolve/main/en/" + target.name, target))
        shutil.copy2(target, context / target.name)
        setup = (context / "setup.py").read_text()
        setup = replace_once(setup, '"allenai/c4",', '"json",')
        setup = replace_once(setup, '"en/c4-train.00000-of-01024.json.gz"', '"/app/c4-train.00000-of-01024.json.gz"')
        (context / "setup.py").write_text(setup)
        dockerfile = replace_once(
            dockerfile,
            "RUN uv run setup.py",
            "COPY c4-train.00000-of-01024.json.gz /app/c4-train.00000-of-01024.json.gz\nRUN uv run setup.py",
        )
        dockerfile = replace_once(dockerfile, "RUN rm setup.py", "RUN rm setup.py /app/c4-train.00000-of-01024.json.gz")
    elif name == "financial-document-processor":
        artifacts.append(uv_binaries("0.8.14", context))
        # The original function is pure file renaming/copying. Invoke it locally
        # with isolated paths; no originals or generator enter the final context.
        generator = runpy.run_path(str(source / "randomize_filenames.py"))
        generator["randomize_directory"](source / "documents", context / "documents")
        before = sorted(sha256(p) for p in (source / "documents").iterdir() if p.is_file())
        after = sorted(sha256(p) for p in (context / "documents").iterdir() if p.is_file())
        if before != after:
            raise ValueError("Randomized document contents differ from originals")
        expected = [
            "FROM ubuntu:24.04 as build",
            "COPY --from=ghcr.io/astral-sh/uv:0.8.14 /uv /uvx /bin/",
            "COPY randomize_filenames.py /root",
            "COPY documents/ /tmp/original_documents/",
            "WORKDIR /root",
            "RUN uv run /root/randomize_filenames.py",
            "FROM ubuntu:24.04 AS target",
            "COPY --from=ghcr.io/astral-sh/uv:0.8.14 /uv /uvx /bin/",
            "COPY --from=build /app/documents /app/documents",
            "WORKDIR /app",
        ]
        if [line.strip() for line in original.splitlines() if line.strip() and not line.startswith("#")] != expected:
            raise ValueError("Financial task Dockerfile changed; review local stage adaptation")
        dockerfile = (
            "FROM ubuntu:24.04\nCOPY uv uvx /bin/\nRUN chmod 755 /bin/uv /bin/uvx\n"
            "COPY documents /app/documents\nWORKDIR /app\n"
        )
        artifacts.append({"operation": "original randomize_directory executed locally", "documents": len(after)})
    elif name == "fix-git":
        repo = CACHE / "downloads/personal-site"
        if not repo.exists():
            subprocess.run(
                ["git", "clone", git_source or "https://github.com/TheMikeMerrill/personal-site.git", str(repo)],
                check=True,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        actual_source = subprocess.check_output(
            ["git", "-C", str(repo), "remote", "get-url", "origin"], text=True
        ).strip()
        if (
            subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--is-shallow-repository"], text=True).strip()
            != "false"
        ):
            raise ValueError("fix-git requires full history, not a shallow clone")
        for ref in ("d7d3e4b^{commit}", "d7d3e4b~1", "refs/heads/master"):
            subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", ref], check=True)
        # A bundle preserves history without copying local Git config/hooks into the sandbox.
        bundle = context / "personal-site.bundle"
        subprocess.run(["git", "-C", str(repo), "bundle", "create", str(bundle), "--all"], check=True)
        setup = (context / "setup.sh").read_text()
        setup = replace_once(
            setup,
            "git clone https://github.com/TheMikeMerrill/personal-site.git",
            "git clone /app/personal-site.bundle personal-site",
        )
        (context / "setup.sh").write_text(setup)
        dockerfile = replace_once(
            dockerfile,
            "RUN bash /app/setup.sh",
            "COPY personal-site.bundle /app/personal-site.bundle\n"
            "RUN bash /app/setup.sh && rm /app/personal-site.bundle",
        )
        artifacts.append(
            {
                "source": actual_source,
                "original_source": "https://github.com/TheMikeMerrill/personal-site.git",
                "commit": subprocess.check_output(["git", "-C", str(repo), "rev-parse", "d7d3e4b"], text=True).strip(),
                "sha256": sha256(bundle),
            }
        )
    (context / "Dockerfile").write_text(dockerfile)
    report = {
        "task": name,
        "source_sha256": tree_hash(source),
        "context_sha256": tree_hash(context),
        "official_environment": False,
        "artifacts": artifacts,
    }
    final = directory / "environment"
    if final.exists():
        shutil.rmtree(final)
    context.rename(final)
    (directory / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{name}: local context ready", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", action="append", choices=NAMES)
    parser.add_argument("--git-source", help="Verified original repository or complete-history mirror for fix-git")
    parser.add_argument("--refresh", action="store_true", help="Regenerate contexts using cached downloads")
    args = parser.parse_args()
    failures = []
    for name in args.task or NAMES:
        try:
            prepare(name, args.git_source, args.refresh)
        except Exception as exc:
            print(f"{name}: FAILED: {exc}", flush=True)
            failures.append(name)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
