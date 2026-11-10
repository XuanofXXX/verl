"""Worker-local GPU load supervisor and exclusive experiment handoff."""

import argparse
import ctypes
import json
import os
import select
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path


def gpu_processes():
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )
    return {int(line.strip()) for line in result.stdout.splitlines() if line.strip()}


class Supervisor:
    def __init__(self, devices, command, state, target, query=gpu_processes):
        self.devices = devices
        self.command = command
        self.state = Path(state)
        self.target = target
        self.query = query
        self.loads = {}
        self.retry_after = 0

    def report(self, phase, error=None):
        data = {
            "phase": phase,
            "updated_at": time.time(),
            "target_percent": self.target,
            "devices": self.devices,
            "load_pids": {device: process.pid for device, process in self.loads.items() if process.poll() is None},
            "error": error,
        }
        pending = self.state.with_suffix(".tmp")
        pending.write_text(json.dumps(data) + "\n")
        pending.replace(self.state)

    def stop_loads(self):
        for process in self.loads.values():
            if process.poll() is None:
                process.terminate()
        deadline = time.monotonic() + 5
        for process in self.loads.values():
            try:
                process.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                process.kill()
        for process in self.loads.values():
            # Never acknowledge a handoff before every load process has exited.
            process.wait(timeout=5)
        self.loads.clear()

    def tick(self, paused):
        if paused:
            self.stop_loads()
            self.report("experiment")
            return
        owned = {process.pid for process in self.loads.values()}
        try:
            external = self.query() - owned
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.stop_loads()
            self.report("gpu_query_failed", str(exc))
            return
        if external:
            self.stop_loads()
            self.report("external_gpu_processes", f"Waiting for GPU processes {sorted(external)}")
            return
        for device, process in list(self.loads.items()):
            if process.poll() is not None:
                del self.loads[device]
                self.retry_after = time.monotonic() + 10
        if time.monotonic() >= self.retry_after:
            for device in range(self.devices):
                if device not in self.loads:
                    self.loads[device] = subprocess.Popen(
                        [*self.command, "--device", str(device)],
                        env=dict(os.environ, GPU_IDLE_PARENT_PID=str(os.getpid())),
                    )
        self.report("idle_load" if len(self.loads) == self.devices else "retrying_load")


def serve(socket_path, state, target, devices=None, command=None, query=gpu_processes):
    if devices is None:
        result = subprocess.check_output([sys.executable, __file__, "device-count"], text=True, timeout=60)
        devices = int(result.strip())
    if devices < 1:
        raise RuntimeError("No visible CUDA devices; idle load cannot start")
    command = command or [sys.executable, __file__, "load", "--target", str(target)]
    supervisor = Supervisor(devices, command, state, target, query)
    clients = set()
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
        server.bind(str(socket_path))
        os.chmod(socket_path, 0o600)
        server.listen(4)
        try:
            while not stopping:
                readable, _, _ = select.select([server, *clients], [], [], 1)
                for connection in readable:
                    if connection is server:
                        client, _ = server.accept()
                        client.settimeout(2)
                        try:
                            if client.recv(64) != b"acquire\n" or clients:
                                client.sendall(b"busy\n")
                                client.close()
                                continue
                            supervisor.stop_loads()
                            supervisor.report("experiment")
                            client.sendall(b"ready\n")
                            clients.add(client)
                        except OSError:
                            client.close()
                    else:
                        try:
                            released = not connection.recv(64)
                        except OSError:
                            released = True
                        if released:
                            clients.remove(connection)
                            connection.close()
                supervisor.tick(bool(clients))
        finally:
            supervisor.stop_loads()
            supervisor.report("stopped")
            for connection in clients:
                connection.close()
            Path(socket_path).unlink(missing_ok=True)


def run_experiment(socket_path, command):
    if not command:
        raise ValueError("An experiment command is required after --")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(60)
        deadline = time.monotonic() + 60
        while True:
            try:
                connection.connect(str(socket_path))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        "Idle supervisor is unavailable; inspect worker-N.idle.log before starting"
                    ) from None
                time.sleep(0.2)
        connection.sendall(b"acquire\n")
        if connection.recv(64) != b"ready\n":
            raise RuntimeError("Another experiment already holds this worker; idle load was not changed")
        env = dict(os.environ, RUN_V1_IDLE_HELD="1")
        # A surviving child keeps the lease if this wrapper is killed with SIGKILL.
        process = subprocess.Popen(command, env=env, start_new_session=True, pass_fds=(connection.fileno(),))

        def forward(signum, frame):
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass

        previous = {}
        for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[signum] = signal.signal(signum, forward)
        try:
            code = process.wait()
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
            # Explicit release also handles inherited descriptors in daemonized children.
            try:
                connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass  # Supervisor shutdown must not change the experiment's exit status.
        return code if code >= 0 else 128 - code


def load_gpu(device, target):
    # Do not leave an orphan load behind if its supervisor is killed.
    parent = int(os.environ.get("GPU_IDLE_PARENT_PID", os.getppid()))
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    if os.getppid() != parent:
        return
    import torch

    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    # Fixed buffers (~192 MiB plus the CUDA context); no accumulating tensors.
    with torch.inference_mode():
        left = torch.randn((4096, 4096), device=f"cuda:{device}")
        right = torch.randn_like(left)
        output = torch.empty_like(left)
        while True:
            start = time.monotonic()
            while time.monotonic() - start < 0.2:
                for _ in range(8):
                    torch.mm(left, right, out=output)
                torch.cuda.synchronize(device)
            elapsed = time.monotonic() - start
            time.sleep(max(0, elapsed * (100 / target - 1)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    service = commands.add_parser("serve")
    service.add_argument("--socket", type=Path, required=True)
    service.add_argument("--state", type=Path, required=True)
    service.add_argument("--target", type=int, default=100)
    load = commands.add_parser("load")
    load.add_argument("--device", type=int, required=True)
    load.add_argument("--target", type=int, default=100)
    run = commands.add_parser("run")
    run.add_argument("--socket", type=Path, required=True)
    run.add_argument("command", nargs=argparse.REMAINDER)
    commands.add_parser("device-count")
    args = parser.parse_args()
    if args.mode in {"serve", "load"} and not 1 <= args.target <= 100:
        parser.error("--target must be between 1 and 100")
    if args.mode == "device-count":
        import torch

        print(torch.cuda.device_count())
    elif args.mode == "serve":
        serve(args.socket, args.state, args.target)
    elif args.mode == "load":
        load_gpu(args.device, args.target)
    else:
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        return run_experiment(args.socket, command)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"[gpu_idle] {exc}") from None
