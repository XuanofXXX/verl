"""One Harbor sandbox per process. stdout is reserved for the JSON protocol."""

import asyncio
import contextlib
import json
import os
import signal
import sys
import time
import traceback
from pathlib import Path


def load_credentials():
    path = os.environ.get("E2B_API_KEY_FILE")
    if path:
        key = Path(path).read_text().strip()
        if not key:
            raise ValueError("Empty E2B_API_KEY_FILE")
        os.environ["E2B_API_KEY"] = key


async def serve(protocol, sandbox_class=None):
    if sandbox_class is None:
        from examples.tmax.sandbox import HarborSandbox

        sandbox_class = HarborSandbox

    task = asyncio.current_task()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    # A valid 64 KiB command can exceed the default 64 KiB line limit after
    # JSON escaping. Match the parent transport's framing limit.
    reader = asyncio.StreamReader(limit=1024 * 1024)
    await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    sandbox = None
    resources = contextlib.AsyncExitStack()
    try:
        while line := await reader.readline():
            try:
                request = json.loads(line)
                method = request["method"]
                if method == "start" and sandbox is None:
                    load_credentials()
                    config = request["config"]
                    pool = config.pop("template_pool", None)
                    if pool:
                        from examples.tmax.pool_client import lease

                        requested = time.monotonic()
                        config["template_map"] = await resources.enter_async_context(
                            lease(config["log_dir"], config["task_sha256"], pool["wait_timeout"])
                        )
                        leased = time.monotonic()
                    sandbox = sandbox_class(**config, backend="me2b")
                    resources.push_async_callback(sandbox.close)
                    await sandbox.start()
                    if pool:
                        metrics = dict(
                            task=Path(config["task_dir"]).name,
                            template_wait_s=leased - requested,
                            sandbox_setup_s=time.monotonic() - leased,
                        )
                        (sandbox.paths.trial_dir / "pool_timing.json").write_text(json.dumps(metrics) + "\n")
                    result = {
                        "episode_timeout": sandbox.episode_timeout,
                        "command_timeout": sandbox.command_timeout,
                        "verifier_timeout": sandbox.verifier_timeout,
                        # This shared worker may be launched from an older Ray
                        # working-directory snapshot during an existing run.
                        "diagnostic_timeout": getattr(sandbox, "diagnostic_timeout", 30),
                        "trial_dir": str(sandbox.paths.trial_dir),
                    }
                elif method == "execute" and sandbox is not None:
                    if "timeout_sec" in request:
                        result = await sandbox.execute(request["command"], timeout_sec=request["timeout_sec"])
                    else:
                        result = await sandbox.execute(request["command"])
                elif method == "verify" and sandbox is not None:
                    result = await sandbox.verify()
                else:
                    raise ValueError(f"Unexpected worker request: {method}")
                response = {"result": result}
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                response = {
                    "error": type(exc).__name__,
                    "trial_dir": str(sandbox.paths.trial_dir) if sandbox is not None else None,
                }
            protocol.write(json.dumps(response) + "\n")
            protocol.flush()
    except asyncio.CancelledError:
        pass
    finally:
        await resources.aclose()


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        asyncio.run(serve(sys.__stdout__))
