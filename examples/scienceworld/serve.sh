#!/usr/bin/env bash
# Start the CPU simulator service in its own Python environment.
set -euo pipefail

: "${SCIWORLD_PYTHON:?Set SCIWORLD_PYTHON to the Python with agentenv-sciworld installed}"
# Ignore inherited Spark/Py4J PYTHONPATH entries; use this environment's JVM bridge.
exec "${SCIWORLD_PYTHON}" -I -m uvicorn agentenv_sciworld.server:app \
    --host "${SCIWORLD_HOST:-0.0.0.0}" \
    --port "${SCIWORLD_PORT:-36001}" \
    --workers 1
