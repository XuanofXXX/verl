# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Follow one training run with wandb beta sync --live and restart failed uploads."""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

# A fatal upload may appear only in wandb-core's debug-sync log while the
# CLI keeps running. Other versions print "wandb: 403 encountered" to stderr.
UPLOAD_FAILURE = re.compile(
    rb"\b403 (?:encountered|forbidden)\b|filestream: fatal error|wandb: Not authenticated\.", re.I
)


def upload_failed(attempt_dir, offsets):
    paths = [attempt_dir / "sync.log", *(attempt_dir / "wandb" / "logs").glob("debug-sync*.log")]
    for path in paths:
        with path.open("rb") as stream:
            stream.seek(offsets.get(path, 0))
            for line in stream:
                if UPLOAD_FAILURE.search(line):
                    return True
                if line.endswith(b"\n"):
                    offsets[path] = stream.tell()
    return False


def stop_upload(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def mirror_environment(config_path):
    if config_path.stat().st_mode & 0o077:
        raise SystemExit("Mirror credentials must be private (chmod 600)")
    config = json.loads(config_path.read_text())
    url = urlsplit(config["url"])
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password:
        raise SystemExit("Invalid W&B mirror URL")
    if not config.get("api_key") or not config.get("entity"):
        raise SystemExit("Missing local W&B API key or entity")
    bypass = ",".join(filter(None, [os.getenv("no_proxy"), os.getenv("NO_PROXY"), url.hostname]))
    env = {k: v for k, v in os.environ.items() if not k.startswith("WANDB_")}
    env.update(
        WANDB_BASE_URL=config["url"],
        WANDB_API_KEY=config["api_key"],
        WANDB_ENTITY=config["entity"],
        no_proxy=bypass,
        NO_PROXY=bypass,
    )
    return env


def mirror_record(record, work_dir, env):
    # W&B stores .syncstate and .synced beside the input. Keep one stable
    # path per destination so retries resume without touching cloud state.
    target = f"{env['WANDB_BASE_URL']}/{env['WANDB_ENTITY']}"
    view = work_dir / hashlib.sha256(target.encode()).hexdigest()[:16] / record.parent.name
    view.mkdir(parents=True, exist_ok=True)
    for name in ("files", "tmp", record.name):
        link = view / name
        if not link.is_symlink():
            link.symlink_to(record.parent / name, target_is_directory=name != record.name)
    return view / record.name


def supervise(run_dir, *, mirror=None, poll_interval=1, retry_delay=2, max_attempts=20, expired=lambda: False):
    run_dir = run_dir.resolve(strict=True)
    records = list(run_dir.glob("run-*.wandb"))
    if len(records) != 1:
        raise SystemExit(f"Expected one run-*.wandb file in {run_dir}")
    record = records[0]
    work_dir = run_dir / "host-sync"
    upload_env = os.environ
    if mirror is not None:
        upload_env = mirror_environment(mirror)
        work_dir = work_dir / "mirror"
        print(f"Local W&B mirror: {upload_env['WANDB_BASE_URL']} ({upload_env['WANDB_ENTITY']})", flush=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    source = mirror_record(record, work_dir, upload_env) if mirror is not None else record
    sync_command = [
        sys.executable,
        "-m",
        "wandb",
        "beta",
        "sync",
        "--live",
        "--no-skip-online",
        "--no-skip-synced",
        "--yes",
    ]
    if mirror is not None:
        sync_command.extend(["--entity", upload_env["WANDB_ENTITY"]])
    for attempt in range(1, max_attempts + 1):
        if expired():
            break
        attempt_dir = Path(tempfile.mkdtemp(prefix=f"attempt-{attempt}-", dir=work_dir))
        env = dict(upload_env, WANDB_DIR=str(attempt_dir.resolve()), WANDB_MODE="online")
        print(f"Starting W&B upload attempt {attempt}/{max_attempts} for {record.name}", flush=True)
        with (attempt_dir / "sync.log").open("wb") as output:
            process = subprocess.Popen(
                [*sync_command, str(source)],
                env=env,
                stdout=output,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            offsets = {}
            try:
                while True:
                    status = process.poll()
                    if upload_failed(attempt_dir, offsets):
                        print("W&B upload reported a 403 or fatal error. Restarting uploader.", flush=True)
                        break
                    if status is not None:
                        if status == 0 and source.with_suffix(".wandb.synced").exists():
                            print(f"W&B synced {record.name}", flush=True)
                            return
                        print(f"W&B upload exited with status {status} without confirmed completion.", flush=True)
                        break
                    if expired():
                        break
                    time.sleep(poll_interval)
            finally:
                stop_upload(process)
        if attempt < max_attempts:
            retry_at = time.monotonic() + retry_delay
            while time.monotonic() < retry_at and not expired():
                time.sleep(poll_interval)
        retry_delay = min(30, retry_delay * 1.5)
    raise SystemExit(f"W&B upload incomplete. Local data retained in {record}")


def follow_experiment(log_dir, *, mirror=None):
    deadline = None

    def finish_training(*_):
        nonlocal deadline
        deadline = time.monotonic() + 30

    signal.signal(signal.SIGTERM, finish_training)
    while True:
        records = list((log_dir / "wandb").glob("offline-run-*/run-*.wandb"))
        if len(records) > 1:
            raise SystemExit(f"Multiple offline runs under {log_dir}; cannot select this experiment's run")
        if records and records[0].stat().st_size >= 7:
            supervise(
                records[0].parent, mirror=mirror, expired=lambda: deadline is not None and time.monotonic() >= deadline
            )
            return
        if deadline is not None:
            return
        time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mirror-config", type=Path, help="Private JSON file containing url, entity and api_key")
    parser.add_argument("--follow-experiment", action="store_true", help="Wait for a run under LOG_DIR/wandb")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.follow_experiment:
        follow_experiment(args.directory, mirror=args.mirror_config)
    else:
        signal.signal(signal.SIGTERM, lambda signum, _frame: sys.exit(128 + signum))
        supervise(args.directory, mirror=args.mirror_config)
