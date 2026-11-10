"""Keep an experiment on its worker independently of the SSH control connection."""

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path


def publish(path, value):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


def serve(run, rank):
    spec = json.loads((run / "job.json").read_text())
    state = run / f"worker-{rank}.json"
    result = run / f"exit-{rank}.json"
    process = None
    reason = "finished"
    stopping = False

    def stop(signum, frame):
        nonlocal stopping, reason
        stopping = True
        reason = f"signal {signum}"

    # There is no controlling terminal. Ignore hangups even if explicitly sent.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with (run / f"supervisor-{rank}.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return  # Repeated start must not duplicate a running experiment.
        if result.exists():
            return
        code = 125
        try:
            publish(state, {"phase": "prepared", "pid": os.getpid(), "updated_at": time.time()})
            deadline = time.monotonic() + 120
            while not (run / "launch").exists():
                if stopping or (run / "stop").exists() or time.monotonic() >= deadline:
                    reason = "cancelled before launch"
                    return
                time.sleep(0.2)
            if (run / "stop").exists() or stopping:
                reason = "cancelled before launch"
                return
            command = [
                "bash",
                spec["remote_run"],
                spec["allocation"],
                str(run),
                str(rank),
                spec["repo"],
                spec["script"],
                *spec["args"],
            ]
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
            sent_stop = False
            last_report = 0
            while process.poll() is None:
                peer_failed = any(
                    (run / f"exit-{peer}.json").exists() for peer in range(spec["workers"]) if peer != rank
                )
                if not sent_stop and (stopping or (run / "stop").exists() or peer_failed):
                    reason = reason if stopping else ("peer exited" if peer_failed else "stop requested")
                    print(f"[run_v1] worker {rank}: {reason}; cleaning up", flush=True)
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    sent_stop = True
                if time.monotonic() - last_report >= 2:
                    publish(
                        state,
                        {
                            "phase": "stopping" if sent_stop else "running",
                            "pid": os.getpid(),
                            "child_pid": process.pid,
                            "updated_at": time.time(),
                        },
                    )
                    last_report = time.monotonic()
                time.sleep(0.2)
            code = process.returncode
            if code < 0:
                code = 128 - code
        finally:
            # Only publish completion after the runner and its cleanup have returned.
            # An unexpected supervisor failure leaves the run blocked for inspection.
            if process is None or process.poll() is not None:
                (run / f"stopped-{rank}").touch()
                publish(result, {"exit_code": code, "reason": reason, "updated_at": time.time()})
                publish(state, {"phase": "finished", "exit_code": code, "updated_at": time.time()})


def start(run, rank):
    with (run / f"worker-{rank}.log").open("ab", buffering=0) as log:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "serve", str(run), str(rank)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    deadline = time.monotonic() + 15
    while not (run / f"worker-{rank}.json").exists():
        if process.poll() is not None or time.monotonic() >= deadline:
            raise RuntimeError(f"Worker {rank} did not prepare; inspect {run}/worker-{rank}.log")
        time.sleep(0.1)
    if (run / f"exit-{rank}.json").exists():
        raise RuntimeError(f"Worker {rank} already exited; inspect its log")
    print(f"Worker {rank} prepared", flush=True)


def follow(run, rank):
    log = run / f"worker-{rank}.log"
    while not log.exists():
        time.sleep(0.2)
    with log.open("rb") as stream:
        stream.seek(max(0, log.stat().st_size - 65536))
        while True:
            data = stream.read(65536)
            if data:
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
                continue
            result = run / f"exit-{rank}.json"
            if result.exists():
                outcome = json.loads(result.read_text())
                print(f"\n[run_v1] worker {rank}: {outcome}", flush=True)
                return outcome["exit_code"]
            time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "serve", "follow"])
    parser.add_argument("run", type=Path)
    parser.add_argument("rank", type=int)
    args = parser.parse_args()
    return {"start": start, "serve": serve, "follow": follow}[args.action](args.run, args.rank)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(
            "[run_v1] Log viewing stopped; the experiment continues. Use run.sh --stop to stop it."
        ) from None
