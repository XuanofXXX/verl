"""Move an existing allocation's SSH tunnels to this development host."""

import argparse
import fcntl
import getpass
import ipaddress
import re
import shlex
import subprocess
import time
from pathlib import Path

from prepare import authorize_relay, check_relay_ports, local_relay, publish_relay, relay_host_keys
from run import ssh_command


def allocation_config(allocation):
    config = allocation / ".secrets/relay.conf"
    if not config.exists():
        raise ValueError(
            "Legacy allocation: running workers cannot reload the relay. "
            "Restore access through the old relay/platform terminal, "
            "or submit a new allocation with the updated script. "
            "No running job or SSH authorization has been changed."
        )
    relay, generation = config.read_text().split()
    ipaddress.ip_address(relay)
    if not re.fullmatch(r"[0-9a-f]{32}", generation):
        raise ValueError("Invalid relay generation")
    env = {}
    for line in (allocation / "run_interactive_worker.sh").read_text().splitlines():
        if line.startswith("export "):
            key, value = line[7:].split("=", 1)
            env[key] = shlex.split(value)[0]
    if env["RELAY_USER"] != getpass.getuser():
        raise ValueError("Rebind must run under the same account that submitted the allocation")
    workers, port_base = int(env["WORKERS"]), int(env["PORT_BASE"])
    if workers < 1 or not 1024 <= port_base <= 65536 - workers:
        raise ValueError("Invalid allocation worker count/port range")
    for rank in range(workers):
        status = allocation / "state" / f"worker-{rank}.status"
        if status.exists() and "relay_protocol=1\n" not in status.read_text():
            raise ValueError(
                f"Worker {rank} has not started with relay reload support; cannot hot-upgrade a running shell"
            )
    return relay, generation, port_base, workers


def worker_reachable(allocation, rank, relay, generation):
    status = allocation / "state" / f"worker-{rank}.status"
    if not status.exists() or time.time() - status.stat().st_mtime > 60:
        return False
    content = status.read_text().splitlines()
    if "phase=tunnel_running" not in content or f"relay_generation={generation}" not in content:
        return False
    if not any(line.startswith(f"relay={relay}:") for line in content):
        return False
    command = ssh_command(allocation, rank, "true")
    command[1] = "-T"
    command[command.index("ConnectTimeout=10")] = "ConnectTimeout=2"
    try:
        return subprocess.run(command, capture_output=True, timeout=5, check=False).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def rebind(allocation, requested=None, wait_timeout=90):
    allocation = allocation.resolve(strict=True)
    # Reject old jobs before writing anything, including the local authorization.
    allocation_config(allocation)
    with (allocation / ".secrets/relay.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another rebind is in progress for this allocation") from None
        old_relay, generation, port_base, workers = allocation_config(allocation)
        relay = local_relay(requested)
        known = allocation / f".secrets/relay_known_hosts.{generation}"
        # Repeating a successful command should not tear down healthy tunnels.
        same_relay = relay == old_relay and known.read_text() == relay_host_keys(relay)
        reachable = (
            [worker_reachable(allocation, rank, relay, generation) for rank in range(workers)] if same_relay else []
        )
        if reachable and all(reachable):
            authorize_relay(allocation, port_base, workers)
            print(f"[run_v1] All {workers} workers are already reachable on this relay ({relay}).")
            return 0
        if any(reachable):
            # Resume a partial takeover without disrupting workers already connected here.
            authorize_relay(allocation, port_base, workers)
            print(f"[run_v1] Relay {relay} is partially connected; waiting for remaining workers...", flush=True)
        else:
            check_relay_ports(relay, port_base, workers)
            generation = publish_relay(allocation, relay, port_base, workers)
            print(f"[run_v1] Published relay {old_relay} -> {relay}; waiting for {workers} workers...", flush=True)
        deadline = time.monotonic() + wait_timeout
        pending = list(range(workers))
        while time.monotonic() < deadline:
            pending = [rank for rank in range(workers) if not worker_reachable(allocation, rank, relay, generation)]
            if not pending:
                print(f"[run_v1] SSH login verified for all {workers} workers.")
                print(f"[run_v1] Connect: bash {shlex.quote(str(allocation / 'connect.sh'))} 0")
                return 0
            time.sleep(2)
        print(
            f"[run_v1] Relay published, but SSH login is not verified for workers {pending}. "
            f"Workers will keep retrying. Inspect {allocation}/state/worker-*.tunnel.log; "
            "check that workers can reach this host's port 22. No GPU job was submitted or stopped."
        )
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("allocation", type=Path, help="Existing output/interactive/<allocation> directory")
    parser.add_argument("--relay-host", help="Worker-reachable local IP; defaults to the first hostname -I address")
    parser.add_argument(
        "--wait-timeout", type=int, default=90, help="Seconds to wait for worker SSH logins (default: 90)"
    )
    args = parser.parse_args(argv)
    if args.wait_timeout < 0:
        parser.error("--wait-timeout must be non-negative")
    try:
        return rebind(args.allocation, args.relay_host, args.wait_timeout)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"[run_v1] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
