"""Prepare a shared-filesystem SSH allocation for a standalone Hope job."""

from __future__ import annotations

import argparse
import configparser
import errno
import fcntl
import getpass
import shlex
import socket
import subprocess
import time
import uuid
from contextlib import ExitStack
from pathlib import Path


def validate(args):
    if not 0 <= args.idle_gpu_util <= 100:
        raise SystemExit("[run_v1] --idle-gpu-util must be between 0 (disabled) and 100")
    try:
        workers = int(args.num_workers or "2")
    except ValueError:
        raise SystemExit("[run_v1] --num-workers must be a positive integer") from None
    port_base = args.port_base if args.port_base is not None else 24000
    if workers < 1 or not 1024 <= port_base <= 65536 - workers:
        raise SystemExit("[run_v1] invalid worker count or relay port range (1024..65535)")


def local_relay(requested=None):
    addresses = subprocess.check_output(["hostname", "-I"], text=True).split()
    if not addresses:
        raise ValueError("hostname -I returned no local addresses")
    relay = requested or addresses[0]
    if relay not in addresses:
        raise ValueError("--relay-host must be an IP of this submission host (from hostname -I)")
    return relay


def check_local_ports(port_base, workers):
    # Hold the whole range while checking; SO_REUSEADDR ignores closed connections in TIME_WAIT.
    with ExitStack() as sockets:
        for port in range(port_base, port_base + workers):
            try:
                sock = sockets.enter_context(socket.socket())
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", port))
                sock.listen(1)
            except OSError as exc:
                if exc.errno not in {errno.EADDRINUSE, errno.EACCES}:
                    raise
                raise RuntimeError(f"Local relay port {port} is occupied or unavailable: {exc}") from exc


def check_relay_ports(relay, port_base, workers):
    check_local_ports(port_base, workers)
    with socket.create_connection((relay, 22), timeout=5):
        pass


def allocated_ports(allocations):
    """Reserve saved allocations even while queued, disconnected or on another relay."""
    reserved = set()
    for worker in allocations.glob("*/run_interactive_worker.sh"):
        env = {}
        try:
            for line in worker.read_text().splitlines():
                if line.startswith(("export PORT_BASE=", "export WORKERS=")):
                    key, value = line[7:].split("=", 1)
                    env[key] = int(shlex.split(value)[0])
            base, count = env["PORT_BASE"], env["WORKERS"]
            if count < 1 or not 1024 <= base <= 65536 - count:
                raise ValueError("invalid port range")
        except (KeyError, ValueError, IndexError) as exc:
            raise ValueError(f"Cannot determine reserved ports from {worker}: {exc}") from exc
        reserved.update(range(base, base + count))
    return reserved


def select_port_base(allocations, workers, requested=None):
    reserved = allocated_ports(allocations)
    if requested is not None:
        if reserved.intersection(range(requested, requested + workers)):
            raise ValueError(
                "Requested relay ports are reserved by an existing allocation; omit --port-base to auto-select"
            )
        check_local_ports(requested, workers)
        return requested
    for base in range(24000, 65537 - workers):
        if reserved.intersection(range(base, base + workers)):
            continue
        try:
            check_local_ports(base, workers)
        except RuntimeError:
            continue
        return base
    raise RuntimeError(f"No contiguous range of {workers} available relay ports in 24000..65535")


def relay_host_keys(relay):
    host_keys = []
    for path in sorted(Path("/etc/ssh").glob("ssh_host_*_key.pub")):
        try:
            fields = path.read_text().split()
        except PermissionError:
            continue
        if len(fields) >= 2:
            host_keys.append(f"{relay} {fields[0]} {fields[1]}\n")
    if not host_keys:
        raise ValueError("cannot read this relay's SSH host public keys from /etc/ssh")
    return "".join(host_keys)


def authorize_relay(run_dir, port_base, workers):
    # Separate login identity from the key used by workers to establish tunnels.
    permits = ",".join(f'permitlisten="127.0.0.1:{port_base + i}"' for i in range(workers))
    key = (run_dir / ".secrets/tunnel.pub").read_text().split()
    marker = "hope_interactive_" + run_dir.name
    auth_line = (
        f'restrict,port-forwarding,command="/bin/false",permitopen="127.0.0.1:1",{permits} {key[0]} {key[1]} {marker}'
    )
    ssh_dir = Path.home() / ".ssh"
    ssh_dir.mkdir(mode=0o700, exist_ok=True)
    authorized = ssh_dir / "authorized_keys"
    with authorized.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        if auth_line not in stream.read().splitlines():
            stream.write("\n" + auth_line + "\n")
    authorized.chmod(0o600)
    (run_dir / "authorization.txt").write_text(
        f"Relay authorization: {authorized}\nRemove the line ending in {marker} after stopping the Hope job.\n"
    )


def probe_relay(run_dir, relay, port_base, workers, known_hosts):
    """Check authentication and every requested reverse port before publishing."""
    command = [
        "ssh",
        "-F",
        "/dev/null",
        "-NT",
        "-i",
        str(run_dir / ".secrets/tunnel"),
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        f"UserKnownHostsFile={known_hosts}",
        "-o",
        "ExitOnForwardFailure=yes",
    ]
    for port in range(port_base, port_base + workers):
        command.extend(["-R", f"127.0.0.1:{port}:127.0.0.1:9"])
    command.append(f"{getpass.getuser()}@{relay}")
    with (run_dir / "state" / "preflight.log").open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 10
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"relay authentication/forwarding failed; see {run_dir}/state/preflight.log")
                try:
                    for port in range(port_base, port_base + workers):
                        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                            pass
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"relay forwarding timed out; see {run_dir}/state/preflight.log") from None
                    time.sleep(0.1)
        finally:
            process.terminate()
            process.wait(timeout=10)


def publish_relay(run_dir, relay, port_base, workers):
    """Publish one atomic host/key generation, only after the probe has exited."""
    generation = uuid.uuid4().hex
    secrets = run_dir / ".secrets"
    known = secrets / f"relay_known_hosts.{generation}"
    known.write_text(relay_host_keys(relay))
    authorize_relay(run_dir, port_base, workers)
    probe_relay(run_dir, relay, port_base, workers, known)
    pending = secrets / f"relay.conf.{generation}"
    pending.write_text(f"{relay} {generation}\n")
    pending.replace(secrets / "relay.conf")
    return generation


def prepare(args, root: Path) -> Path:
    """Use this submission host as relay; install a restricted, per-allocation key."""
    validate(args)
    allocations = root / "output/interactive"
    allocations.mkdir(parents=True, exist_ok=True)
    # Serialize selection through persistence so simultaneous submissions cannot choose the same range.
    with (allocations / ".ports.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        port_base = select_port_base(allocations, int(args.num_workers), args.port_base)
        selected = argparse.Namespace(**(vars(args) | {"port_base": port_base}))
        return prepare_allocation(selected, root)


def prepare_allocation(args, root):
    workers = int(args.num_workers or "2")
    relay = local_relay(args.relay_host)
    check_relay_ports(relay, args.port_base, workers)
    run_dir = root / "output" / "interactive" / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True, mode=0o700)
    secrets = run_dir / ".secrets"
    secrets.mkdir(mode=0o700)
    (run_dir / "state").mkdir(mode=0o700)
    (run_dir / ".hopeignore").write_text(".secrets/\nstate/\n")
    for name in ["tunnel", "login", *[f"host-{i}" for i in range(workers)]]:
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(secrets / name)], check=True)
    publish_relay(run_dir, relay, args.port_base, workers)
    (run_dir / "gpu_idle.py").write_text((Path(__file__).parent / "gpu_idle.py").read_text())
    env = {
        "INTERACTIVE_DIR": str(run_dir),
        "RELAY_HOST": relay,
        "RELAY_USER": getpass.getuser(),
        "PORT_BASE": str(args.port_base),
        "WORKERS": str(workers),
        "IDLE_GPU_UTIL": str(args.idle_gpu_util),
    }
    header = "#!/usr/bin/env bash\nset -euo pipefail\n" + "".join(
        f"export {key}={shlex.quote(value)}\n" for key, value in env.items()
    )
    worker = run_dir / "run_interactive_worker.sh"
    worker.write_text(header + (Path(__file__).parent / "run_interactive_worker.sh").read_text())
    connect = run_dir / "connect.sh"
    connect.write_text(
        header
        + r"""
worker=${1:-0}
[[ "$worker" =~ ^(0|[1-9][0-9]*)$ && "$worker" -lt "$WORKERS" ]] || { echo "Invalid worker index" >&2; exit 2; }
read -r relay generation < "$INTERACTIVE_DIR/.secrets/relay.conf"
if [[ " $(hostname -I) " != *" $relay "* ]]; then
    echo "Run connect.sh on relay $relay (or use rebind.sh here)" >&2
    exit 1
fi
# Run on the relay. All reverse ports deliberately bind only to loopback.
known="$INTERACTIVE_DIR/.secrets/worker-$worker.known_hosts"
read -r kind key rest < "$INTERACTIVE_DIR/.secrets/host-$worker.pub"
printf 'worker-%s %s %s\n' "$worker" "$kind" "$key" > "$known"
printf -v remote 'source %q; exec bash -i' "$INTERACTIVE_DIR/state/worker-$worker.env"
printf -v remote_command 'bash -lc %q' "$remote"
exec ssh -t -F /dev/null -i "$INTERACTIVE_DIR/.secrets/login" -p "$((PORT_BASE + worker))" \
    -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o "HostKeyAlias=worker-$worker" \
    -o "UserKnownHostsFile=$known" "$RELAY_USER@127.0.0.1" "$remote_command"
"""
    )
    connect.chmod(0o700)
    experiment = run_dir / "experiment.sh"
    experiment.write_text(
        header
        + r"""
rank=${AFO_TASK_ID:?Run experiment.sh inside the worker after connect.sh}
source "$INTERACTIVE_DIR/state/worker-$rank.env"
if [[ -n "${RUN_V1_IDLE_SOCKET:-}" ]]; then
    exec "$RUN_V1_IDLE_PYTHON" "$INTERACTIVE_DIR/gpu_idle.py" run --socket "$RUN_V1_IDLE_SOCKET" -- "$@"
fi
exec "$@"
"""
    )
    experiment.chmod(0o700)
    print(f"[run_v1] interactive directory: {run_dir}")
    print(f"[run_v1] relay ports: {args.port_base}..{args.port_base + workers - 1} (saved in allocation)")
    print(f"[run_v1] idle GPU load target: {args.idle_gpu_util}% (0 disables it)")
    print(f"[run_v1] relay={relay}:22; connect ON THIS HOST: bash {connect} 0")
    return worker


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Submit persistent SSH workers through Hope; no training is launched.")
    parser.add_argument("--relay-host", help="Worker-reachable IP of this host; defaults to first hostname -I address")
    parser.add_argument(
        "--port-base", type=int, help="First relay port; default: automatically select a free range >=24000"
    )
    parser.add_argument("-n", "--num-workers", default="2")
    parser.add_argument(
        "--idle-gpu-util",
        type=int,
        default=100,
        help="Idle GPU load duty percentage on every visible GPU; 0 disables it (default: 100)",
    )
    parser.add_argument(
        "-q", "--queue", default="open_training", help="llm, open_training, or a full queue name in this usergroup"
    )
    parser.add_argument("--image", help="Override the image; must include ssh and sshd")
    parser.add_argument(
        "--prepare-only", action="store_true", help="Prepare keys/config and test relay, without submitting GPUs"
    )
    args = parser.parse_args(argv)
    validate(args)
    return args


def render_hope(worker, args):
    config = configparser.ConfigParser(interpolation=None)
    # Environment variable suffixes are case-sensitive on the platform.
    config.optionxform = str
    config.read(Path(__file__).with_name("run_v1.hope"))
    queue = args.queue
    if queue in {"llm", "open_training"}:
        queue = "root.zw05_training_cluster.hadoop-peisongpa." + queue
    config["resource"]["queue"] = queue
    config["roles"]["workers"] = str(args.num_workers)
    if args.image:
        config["docker"]["afo.docker.image.name"] = args.image
    hope = worker.with_name("run_v1.hope")
    with hope.open("w") as stream:
        config.write(stream)
    return hope


def main(argv=None):
    args = parse_args(argv)
    try:
        worker = prepare(args, Path(__file__).resolve().parents[3])
        hope = render_hope(worker, args)
        print(f"[run_v1] configuration: {hope}", flush=True)
        command = ["hope", "run", str(hope), "--creator=xiachunxuan"]
        print(f"[run_v1] submit from {worker.parent}: {shlex.join(command)}", flush=True)
        if args.prepare_only:
            return 0
        return subprocess.run(command, cwd=worker.parent, check=False).returncode
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"[run_v1] {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
