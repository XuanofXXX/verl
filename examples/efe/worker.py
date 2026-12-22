"""Isolate the ME2B SDK in .venv-harbor; reuse the terminal worker protocol."""

import asyncio
import contextlib
import sys

from harbor_me2b.training_worker import serve

from examples.efe.sandbox import EFESandbox

if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        asyncio.run(serve(sys.__stdout__, sandbox_class=EFESandbox))
