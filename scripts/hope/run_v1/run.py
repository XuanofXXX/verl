"""Launch one experiment on every worker of an existing allocation in local tmux."""

import argparse
import configparser
import fcntl
import json
import shlex
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def current_run(allocation):
    pointer = allocation / "state/current_run.json"
    return Path(json.loads(pointer.read_text())["run"]) if pointer.exists() else None


def run_finished(run, workers):
    return all((run / f"exit-{rank}.json").exists() for rank in range(workers))


def start_workers(allocation, run, workers):
    def prepare(rank):
        remote = shlex.join(["python3", str(HERE / "remote_job.py"), "start", str(run), str(rank)])
        command = ssh_command(allocation, rank, remote)
        command[1] = "-T"
        subprocess.run(command, check=True, timeout=40)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Consume every future so an error cancels the entire prepared run.
        futures = [pool.submit(prepare, rank) for rank in range(workers)]
        errors = []
        for future in futures:
            try:
                future.result()
            except Exception as exc:
                (run / "stop").touch()
                errors.append(str(exc))
        if errors:
            raise RuntimeError("Worker preparation failed; run cancelled: " + "; ".join(errors))


def allocation_workers(path):
    config = configparser.ConfigParser()
    config.read(path / ("run_v1.hope" if (path / "run_v1.hope").exists() else "interactive.hope"))
    workers = config.getint("roles", "workers", fallback=2)
    if workers < 1:
        raise ValueError("Allocation must have at least one worker")
    return workers


def allocation_ready(path):
    relay_config = path / ".secrets/relay.conf"
    generation = None
    if relay_config.exists():
        _, generation = relay_config.read_text().split()
    for rank in range(allocation_workers(path)):
        status = path / "state" / f"worker-{rank}.status"
        if not status.exists() or time.time() - status.stat().st_mtime > 60:
            return False
        content = status.read_text()
        if "phase=tunnel_running\n" not in content:
            return False
        if generation and f"relay_generation={generation}\n" not in content:
            return False
    return True


def select_allocation(explicit=None):
    if explicit:
        path = Path(explicit).resolve()
        if not allocation_ready(path):
            raise ValueError(f"Allocation is not ready (fresh tunnel_running status required): {path}")
        return path
    candidates = [p for p in (ROOT / "output/interactive").glob("*") if allocation_ready(p)]
    if len(candidates) != 1:
        raise ValueError(
            f"Found {len(candidates)} ready allocations; use --allocation PATH, or submit/wait for workers first"
        )
    return candidates[0]


def ssh_command(allocation, rank, remote):
    # Read only literal exports written by prepare.py; never execute the worker script.
    env = {}
    for line in (allocation / "run_interactive_worker.sh").read_text().splitlines():
        if line.startswith("export "):
            key, value = line[7:].split("=", 1)
            env[key] = shlex.split(value)[0]
    kind, key, *_ = (allocation / f".secrets/host-{rank}.pub").read_text().split()
    known = allocation / f".secrets/worker-{rank}.known_hosts"
    known.write_text(f"worker-{rank} {kind} {key}\n")
    return [
        "ssh",
        "-tt",
        "-F",
        "/dev/null",
        "-i",
        str(allocation / ".secrets/login"),
        "-p",
        str(int(env["PORT_BASE"]) + rank),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"HostKeyAlias=worker-{rank}",
        "-o",
        f"UserKnownHostsFile={known}",
        f"{env['RELAY_USER']}@127.0.0.1",
        shlex.join(["bash", "-lc", remote]),
    ]


def tmux(*args):
    return subprocess.check_output(["tmux", *args], text=True).strip()


def previous_terminals_active(session):
    panes = tmux("list-panes", "-s", "-t", session, "-F", "#{pane_dead}:#{@run_v1_role}").splitlines()
    # Monitoring persists after training finishes and must not block the next experiment.
    for line in panes:
        dead, _, role = line.partition(":")
        if role != "monitor" and dead != "1":
            return True
    return not panes


def split_workers(pane0, commands, role):
    tmux("set-option", "-w", "-t", pane0, "remain-on-exit", "on")
    tmux("set-option", "-w", "-t", pane0, "@run_v1_role", role)
    tmux("set-option", "-w", "-t", pane0, "pane-base-index", "0")
    tmux("set-option", "-w", "-t", pane0, "pane-border-status", "top")
    tmux("set-option", "-w", "-t", pane0, "pane-border-format", "worker #{pane_index}")
    previous = pane0
    for command in commands[1:]:
        previous = tmux("split-window", "-d", "-h", "-P", "-F", "#{pane_id}", "-t", previous, command)
        tmux("select-layout", "-t", pane0, "tiled")
    tmux("select-pane", "-t", pane0)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--allocation", help="Default: the sole ready allocation; accepted before or after script")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--attach", action="store_true", help="Recreate windows for the current experiment")
    actions.add_argument("--stop", action="store_true", help="Request worker-local cleanup, even if SSH is down")
    actions.add_argument("--status", action="store_true", help="Show the current experiment's worker states")
    parser.add_argument("script", type=Path, nargs="?")
    raw = list(sys.argv[1:] if argv is None else argv)
    trailing = []
    if "--" in raw:
        boundary = raw.index("--")
        trailing = raw[boundary + 1 :]
        raw = raw[:boundary]
    args, experiment_args = parser.parse_known_args(raw)
    args.args = experiment_args + trailing
    if args.attach or args.stop or args.status:
        if args.script or args.args:
            parser.error("--attach/--stop/--status does not accept an experiment script or arguments")
    elif args.script is None:
        parser.error("an experiment script is required")
    return args


def main():
    args = parse_args()
    action = any(getattr(args, name, False) for name in ("attach", "stop", "status"))
    # Shared run records remain accessible while the relay is disconnected.
    if action:
        allocation = Path(args.allocation).resolve() if args.allocation else select_allocation()
        run = current_run(allocation)
        if run is None:
            raise ValueError("No detached run recorded for this allocation; legacy runs cannot be adopted")
        spec = json.loads((run / "job.json").read_text())
        if args.stop:
            (run / "stop").touch()
            print(f"Stop requested: {run}\nWorkers will clean up Ray; use --status to confirm completion.")
            return
        if args.status:
            print(f"Run: {run}")
            for rank in range(spec["workers"]):
                result = run / f"exit-{rank}.json"
                state = run / f"worker-{rank}.json"
                record = result if result.exists() else state
                value = json.loads(record.read_text()) if record.exists() else {"phase": "unconfirmed"}
                if not result.exists() and time.time() - value.get("updated_at", 0) > 30:
                    value["warning"] = "stale/unconfirmed; do not assume the experiment has stopped"
                print(f"worker {rank}: {value}")
            return
        show_windows(allocation, run, spec["workers"], Path(spec["script"]).stem)
        return

    script = args.script.resolve(strict=True)
    allocation = select_allocation(args.allocation)
    relay_config = allocation / ".secrets/relay.conf"
    if relay_config.exists():
        relay, _ = relay_config.read_text().split()
        if relay not in subprocess.check_output(["hostname", "-I"], text=True).split():
            raise ValueError(f"Run on relay {relay}, or use scripts/hope/run_v1/rebind.sh {allocation} here first")
    workers = allocation_workers(allocation)
    session = "afo-" + allocation.name
    with (allocation / "state/launch.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = current_run(allocation)
        if previous is not None:
            previous_workers = json.loads((previous / "job.json").read_text())["workers"]
            if not run_finished(previous, previous_workers):
                raise ValueError("Previous experiment is still active or unconfirmed; use --status, --attach or --stop")
        else:
            # Legacy jobs ran through SSH. Never silently replace an unfinished one.
            for old in (allocation / "runs").glob("*"):
                if (old / "go").exists() and not all((old / f"stopped-{rank}").exists() for rank in range(workers)):
                    raise ValueError(f"Legacy experiment has not confirmed stopping: {old}")
            exists = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0
            if exists and previous_terminals_active(session):
                raise ValueError(f"Previous terminals are still active. Inspect: tmux attach -t {session}")
        run = allocation / "runs" / uuid.uuid4().hex
        run.mkdir(parents=True, mode=0o700)
        spec = {
            "allocation": str(allocation),
            "repo": str(ROOT),
            "script": str(script),
            "args": args.args,
            "workers": workers,
            "remote_run": str(HERE / "remote_run.sh"),
        }
        (run / "job.json").write_text(json.dumps(spec) + "\n")
        pointer = allocation / "state/current_run.tmp"
        pointer.write_text(json.dumps({"run": str(run)}) + "\n")
        pointer.replace(allocation / "state/current_run.json")
        try:
            start_workers(allocation, run, workers)
            show_windows(allocation, run, workers, script.stem)
            (run / "launch").touch()
        except BaseException:
            (run / "stop").touch()
            raise


def show_windows(allocation, run, workers, title):
    session = "afo-" + allocation.name
    exists = subprocess.run(["tmux", "has-session", "-t", session], capture_output=True).returncode == 0
    if exists:
        tmux("kill-session", "-t", session)
    commands = []
    monitors = []
    for rank in range(workers):
        commands.append(shlex.join([sys.executable, str(HERE / "remote_job.py"), "follow", str(run), str(rank)]))
        monitor = shlex.join(["bash", str(HERE / "remote_monitor.sh"), str(allocation), str(rank), str(ROOT)])
        monitors.append(shlex.join(ssh_command(allocation, rank, monitor)))
    # Gate startup until both windows exist and remain-on-exit is configured.
    gate = run / f"view-{uuid.uuid4().hex}.go"

    def gated(command):
        return f"while [ ! -f {shlex.quote(str(gate))} ]; do sleep 0.2; done; exec {command}"

    pane0 = tmux("new-session", "-d", "-P", "-F", "#{pane_id}", "-s", session, "-n", title, gated(commands[0]))
    if tmux("display-message", "-p", "-t", pane0, "#{window_index}") != "0":
        tmux("move-window", "-s", pane0, "-t", f"{session}:0")
    split_workers(pane0, [gated(command) for command in commands], "training")
    monitor0 = tmux(
        "new-window", "-d", "-P", "-F", "#{pane_id}", "-t", f"{session}:1", "-n", "nvitop", gated(monitors[0])
    )
    split_workers(monitor0, [gated(command) for command in monitors], "monitor")
    layout = tmux("display-message", "-p", "-t", pane0, "#{window_layout}")
    tmux("select-layout", "-t", monitor0, layout)
    tmux("select-window", "-t", pane0)
    gate.touch()
    print(f"Allocation: {allocation}\nRun: {run}\nOpen: tmux attach -t {session}")
    print("Window 0: experiments; window 1: nvitop per worker (Ctrl+B, then 1).")
    print("Ctrl+C/closing tmux only stops viewing; experiments continue on workers.")
    print(f"Stop: bash scripts/hope/run_v1/run.sh --allocation {shlex.quote(str(allocation))} --stop")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"[run_v1] {exc}") from None
