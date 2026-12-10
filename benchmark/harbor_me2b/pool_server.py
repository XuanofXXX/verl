"""Serve one job's qualified task hashes. Closing a worker connection releases its lease."""

import hmac
import json
import logging
import os
import secrets
import signal
import socketserver
import sys
import threading
from pathlib import Path

import yaml

from harbor_me2b.template_pool import Platform, TemplatePool, save
from harbor_me2b.training_worker import load_credentials


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.connection.settimeout(10)
        try:
            request = json.loads(self.rfile.readline(1024))
            if not hmac.compare_digest(request["token"], self.server.token):
                return
            digest = request["digest"]
            task = self.server.tasks[digest]
            if request["method"] == "prefetch":
                self.server.pool.prefetch(task, digest)
                return
            if request["method"] != "acquire":
                return
            with self.server.pool.acquire(task, digest, self.server.timeout_seconds) as mapping:
                self.wfile.write(json.dumps({"mapping": str(mapping)}).encode() + b"\n")
                self.connection.settimeout(None)
                self.rfile.read(1)
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            logging.exception("Template request failed")
            self.wfile.write(json.dumps({"error": str(exc)}).encode() + b"\n")


class Server(socketserver.ThreadingTCPServer):
    request_queue_size = 512
    daemon_threads = False


def run(config_path, endpoint, host):
    load_credentials()
    settings = yaml.safe_load(config_path.read_text())[0]["sandbox"]
    options = settings["template_pool"]
    rows = json.loads(Path(options["manifest"]).read_text())["tasks"]
    root = endpoint.parent
    recipes = json.loads(Path(settings["template_map"]).read_text())
    platform = Platform(
        root, options["base"], options.get("shared_base"), settings.get("persistent_env"), recipes=recipes
    )
    pool = TemplatePool(platform, options["capacity"], options["workers"])
    with Server((host, 0), Handler) as server:
        server.pool = pool
        server.tasks = {r["task_sha256"]: Path(r["task_dir"]) for r in rows}
        server.timeout_seconds = options["wait_timeout"]
        server.token = secrets.token_hex(32)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            save(endpoint, dict(host=host, port=server.server_address[1], token=server.token, pid=os.getpid()))
            sys.stdin.buffer.read(1)
        finally:
            endpoint.unlink(missing_ok=True)
            pool.stop_accepting()
            server.shutdown()
            server.server_close()
            pool.close()


if __name__ == "__main__":
    os.umask(0o077)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("harbor_me2b.template_pool").setLevel(logging.INFO)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    run(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
