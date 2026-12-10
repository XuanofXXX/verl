# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Create an online W&B run and sync a sample training metric."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit


def safe_url(value):
    """Report an endpoint without URL credentials or query parameters."""
    if not value:
        return None
    parts = urlsplit(value)
    return urlunsplit((parts.scheme, parts.netloc.rsplit("@", 1)[-1], parts.path, "", ""))


def check_background_upload(run):
    """Surface fatal SDK service errors that log()/finish() do not raise.

    Read only this run's service log. Raw messages stay inside the exception
    classifier: they may contain signed URLs or credentials.
    """
    log_path = Path(run.dir).parent / "logs" / "debug-internal.log"
    try:
        with log_path.open() as log:
            for line in log:
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                message = record.get("msg", "")
                if "filestream: fatal error" in message:
                    raise RuntimeError(message)
    except FileNotFoundError:
        # Some SDK versions only report sync errors through finish().
        pass


def check(project, output_dir):
    """Log one metric to a dedicated run and wait for the SDK to finish syncing."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("WANDB_API_KEY", "")
    result = {
        "mode": os.environ.get("WANDB_MODE", "online").lower(),
        "project": project,
        "base_url": safe_url(os.environ.get("WANDB_BASE_URL")),
        "https_proxy": safe_url(os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY")),
        "key_fingerprint": hashlib.sha256(key.encode()).hexdigest()[:12] if key else None,
        "stages": [],
    }
    run = None
    stage = "configuration"

    def progress(name):
        nonlocal stage
        stage = name
        print(f"[wandb-check] {datetime.now().isoformat(timespec='seconds')} {name}", flush=True)

    try:
        print("[wandb-check] " + json.dumps(result), flush=True)
        if result["mode"] in ("offline", "disabled", "dryrun"):
            result["status"] = "skipped"
            print("[wandb-check] SKIP: offline/disabled mode; network connectivity was not tested.", flush=True)
            return result
        if not key:
            print("[wandb-check] WANDB_API_KEY is missing.", file=sys.stderr, flush=True)
            raise ValueError("WANDB_API_KEY must be set for the online connectivity check")

        import wandb

        result["sdk_version"] = wandb.__version__
        result["base_url"] = safe_url(wandb.Settings().base_url)
        print("[wandb-check] SDK endpoint: " + result["base_url"], flush=True)
        progress("init")
        run = wandb.init(
            mode="online",
            project=project,
            entity=os.environ.get("WANDB_ENTITY"),
            id=uuid.uuid4().hex[:8],
            resume="never",
            name="connectivity-check-" + datetime.now().strftime("%Y%m%d-%H%M%S"),
            group="connectivity-check",
            job_type="connectivity-check",
            tags=["connectivity-check"],
            dir=str(output_dir.resolve()),
            config={"purpose": "preflight metric upload", "optimizer_steps": 0},
            settings=wandb.Settings(
                init_timeout=30,
                finish_timeout=30,
                finish_timeout_raises=True,
                x_graphql_timeout_seconds=15,
                x_graphql_retry_max=0,
                x_file_transfer_timeout_seconds=15,
                x_file_transfer_retry_max=0,
                console="off",
            ),
        )
        result["base_url"] = safe_url(run.settings.base_url)
        result["run_url"] = run.url
        result["stages"].append("init_ok")
        progress("scalar")
        run.log({"connectivity/scalar": 1}, step=0, commit=True)
        result["stages"].append("scalar_queued")
        progress("finish")
        run.finish()
        result["stages"].append("finish_ok")
        # The service can report a fatal filestream error without raising in finish().
        progress("upload")
        check_background_upload(run)
        result["stages"].append("upload_ok")
        result["status"] = "passed"
        print("[wandb-check] PASS: " + result["run_url"], flush=True)
    except Exception as error:
        result["status"] = "failed"
        result["failed_stage"] = stage
        result["retryable"] = False
        # Do not dump request objects, environment variables or a raw traceback:
        # proxy URLs and SDK exceptions may contain credentials.
        result["exception_types"] = []
        statuses = set()
        while error is not None and len(result["exception_types"]) < 6:
            result["exception_types"].append(type(error).__name__)
            message = str(error).lower()
            statuses.update(re.findall(r"\b[45]\d\d\b", message))
            # Keep the standalone preflight free of verl/Torch imports. Its
            # fresh child processes only need the SDK and standard library.
            if isinstance(error, (TimeoutError, ConnectionError)) or type(error).__name__ in (
                "Timeout",
                "ConnectTimeout",
                "ReadTimeout",
                "ConnectionError",
            ):
                result["retryable"] = True
            if "403" in message and ("<!doctype html" in message or "<html" in message):
                result["retryable"] = True
            if re.search(r"\b(?:http|status|error|response)[^\n]{0,30}\b(?:429|50[0-9]|51[0-1])\b", message):
                result["retryable"] = True
            if type(error).__name__ in ("CommError", "WandbApiFailedError") and any(
                text in message for text in ("timed out", "timeout", "connection reset", "connection refused", "eof")
            ):
                result["retryable"] = True
            error = error.__cause__ or error.__context__
        result["http_statuses"] = sorted(statuses)
        print(f"[wandb-check] FAIL at {stage}: {' <- '.join(result['exception_types'])}", file=sys.stderr, flush=True)
        if statuses:
            print(f"[wandb-check] HTTP status: {', '.join(sorted(statuses))}", file=sys.stderr, flush=True)
        if run is not None:
            try:
                run.finish(exit_code=1)
            except Exception:
                pass
    finally:
        (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def check_with_retries(project, output_dir, *, max_attempts=10, retry_delay=2, attempt_timeout=120):
    """Retry every failed diagnostic in a fresh process, up to ten attempts by default."""
    if max_attempts < 1 or retry_delay < 0 or attempt_timeout <= 0:
        raise ValueError("Invalid W&B preflight retry limits")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    attempts = []
    result = {"status": "failed"}
    delay = retry_delay
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            print(f"[wandb-check] Retrying in {delay:g}s with a fresh process", flush=True)
            time.sleep(delay)
            delay = min(delay * 1.5, max(retry_delay, 30))
        attempt_dir = output_dir / f"attempt_{attempt}"
        attempt_dir.mkdir(parents=True, exist_ok=True)
        print(f"[wandb-check] Attempt {attempt}/{max_attempts}: {attempt_dir}", flush=True)
        with (attempt_dir / "connectivity.log").open("w") as log:
            try:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.hope.check_wandb",
                        "--single-attempt",
                        "--project",
                        project,
                        "--output-dir",
                        str(attempt_dir),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=attempt_timeout,
                    check=False,
                )
                result_file = attempt_dir / "result.json"
                result = json.loads(result_file.read_text()) if result_file.exists() else {"status": "failed"}
                # A missing result or an abnormal exit is not a successful check.
                if process.returncode != 0 and result.get("status") in ("passed", "skipped"):
                    result = {"status": "failed", "failed_stage": "process_exit"}
            except subprocess.TimeoutExpired:
                result = {"status": "failed", "failed_stage": "attempt_timeout", "retryable": True}
        attempts.append(dict(result))
        result = dict(result, attempts=list(attempts))
        (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            f"[wandb-check] Attempt {attempt}: {result['status']} "
            f"stage={result.get('failed_stage', 'complete')} HTTP={result.get('http_statuses', [])} "
            f"retryable={result.get('retryable', False)}",
            flush=True,
        )
        if result["status"] in ("passed", "skipped"):
            break
    return result


def main():
    """Exit unsuccessfully when the online preflight fails."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--single-attempt", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--retry-delay", type=float, default=2)
    parser.add_argument("--attempt-timeout", type=float, default=120)
    args = parser.parse_args()
    if args.single_attempt:
        result = check(args.project, args.output_dir)
    else:
        result = check_with_retries(
            args.project,
            args.output_dir,
            max_attempts=args.max_attempts,
            retry_delay=args.retry_delay,
            attempt_timeout=args.attempt_timeout,
        )
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
