"""One Harbor sandbox per process. stdout is reserved for the JSON protocol."""

import asyncio
import contextlib
import json
import os
import signal
import sys
import traceback
from pathlib import Path


def load_credentials():
    path = os.environ.get("E2B_API_KEY_FILE")
    if path:
        key = Path(path).read_text().strip()
        if not key:
            raise ValueError("Empty E2B_API_KEY_FILE")
        os.environ["E2B_API_KEY"] = key


async def serve(protocol):
    from examples.tmax.sandbox import HarborSandbox

    task = asyncio.current_task()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    # A valid 64 KiB command can exceed the default 64 KiB line limit after
    # JSON escaping. Match the parent transport's framing limit.
    reader = asyncio.StreamReader(limit=1024 * 1024)
    await asyncio.get_running_loop().connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), sys.stdin)
    sandbox = None
    try:
        while line := await reader.readline():
            try:
                request = json.loads(line)
                method = request["method"]
                if method == "start" and sandbox is None:
                    load_credentials()
                    sandbox = HarborSandbox(**request["config"], backend="me2b")
                    await sandbox.start()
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
        if sandbox is not None:
            await sandbox.close()


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        asyncio.run(serve(sys.__stdout__))
