"""Job-local template coordinator client. A live connection pins the template until sandbox cleanup."""

import asyncio
import json
import logging
import os
import socket
import subprocess
import time
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def endpoint(log_dir):
    return Path(log_dir).resolve() / ".template-pool" / "endpoint.json"


def request(log_dir, digest, method):
    address = json.loads(endpoint(log_dir).read_text())
    data = json.dumps(dict(token=address["token"], digest=digest, method=method)).encode() + b"\n"
    return (address["host"], address["port"]), data


def prefetch(log_dir, digest):
    try:
        address, data = request(log_dir, digest, "prefetch")
        with socket.create_connection(address, timeout=2) as sock:
            sock.sendall(data)
    except OSError as exc:
        logger.warning("TMax prefetch unavailable for %s: %s", digest, exc)


@asynccontextmanager
async def lease(log_dir, digest, timeout):
    address, data = request(log_dir, digest, "acquire")
    reader, writer = await asyncio.wait_for(asyncio.open_connection(*address), timeout=10)
    try:
        writer.write(data)
        await writer.drain()
        line = await asyncio.wait_for(reader.readline(), timeout)
        if not line:
            raise RuntimeError("Template coordinator disconnected")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(response["error"])
        yield response["mapping"]
    finally:
        writer.close()
        await writer.wait_closed()


def stop_coordinator(process):
    # Forked DataLoader workers may retain copies of our write end through fit().
    # The server reads one byte or EOF. A byte also works while other writers exist.
    try:
        process.stdin.write(b"Q")
        process.stdin.flush()
    except BrokenPipeError:
        pass
    finally:
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
    return process.wait(timeout=1200)


@contextmanager
def coordinator(config_path, log_dir, host):
    config = yaml.safe_load(Path(config_path).read_text())[0]["sandbox"]
    path = endpoint(log_dir)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = os.environ.copy()
    repo = config["repo_dir"]
    env.update(config["connection_env"], E2B_API_KEY_FILE=config["api_key_file"], PYTHONPATH=f"{repo}:{repo}/benchmark")
    for key in ("no_proxy", "NO_PROXY"):
        env[key] = env.get(key, "") + ",localhost,127.0.0.1,.sankuai.com"
    with (path.parent / "pool.log").open("a") as log:
        process = subprocess.Popen(
            [
                config["python"],
                "-u",
                "-m",
                "harbor_me2b.pool_server",
                str(Path(config_path).resolve()),
                str(path),
                host,
            ],
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=repo,
        )
        try:
            deadline = time.monotonic() + 180
            while True:
                if path.exists():
                    address = json.loads(path.read_text())
                    if address.get("pid") == process.pid and address.get("host") == host:
                        break
                if process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Template coordinator failed to start; see {log.name}")
                time.sleep(0.2)
            yield
        finally:
            if stop_coordinator(process):
                raise RuntimeError(f"Template coordinator failed; inspect {log.name}")
