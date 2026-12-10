# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Bounded retries for W&B failures, without logging credentials."""

import logging
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import orjson

logger = logging.getLogger(__name__)

# One worker preserves step order and keeps Table mutation/serialization together.
# Executor shutdown drains pending records at normal interpreter exit. Training
# never waits for this worker, including during init and finish.
_executor = None
_executor_lock = threading.Lock()
_worker_context = threading.local()


def submit_wandb(action):
    """Queue W&B work without waiting; nested work runs in the same worker."""
    if getattr(_worker_context, "active", False):
        return action()

    def run():
        _worker_context.active = True
        try:
            return action()
        except Exception as error:
            # Do not print SDK exceptions: they may contain signed URLs/keys.
            logger.error("Background W&B operation failed (%s)", type(error).__name__)
            raise
        finally:
            _worker_context.active = False

    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="verl-wandb")
        return _executor.submit(run)


def wait_wandb(timeout=None):
    """Drain queued work explicitly, for callers that require a flush (and tests).

    This only waits for completion; operation failures are reported by the
    futures returned by submit_wandb. Never call from the worker itself.
    """
    if getattr(_worker_context, "active", False):
        raise RuntimeError("Cannot wait for W&B from its own worker")
    submit_wandb(lambda: None).result(timeout=timeout)


class WandbRetryExhausted(RuntimeError):
    """A transient W&B operation failed on every attempt."""


def is_retryable_wandb_error(error):
    """Recognize transport failures eligible for fallback after retries.

    All errors are retried; regular permission/authentication denials are
    re-raised after exhaustion instead of being silently handled by fallback.
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        message = str(error).lower()
        if isinstance(error, (TimeoutError, ConnectionError)):
            return True
        # requests and W&B wrap transport errors in SDK-specific exceptions.
        if type(error).__name__ in ("Timeout", "ConnectTimeout", "ReadTimeout", "ConnectionError"):
            return True
        if "403" in message and ("<!doctype html" in message or "<html" in message):
            return True
        if re.search(r"\b(?:http|status|error|response)[^\n]{0,30}\b(?:429|50[0-9]|51[0-1])\b", message):
            return True
        if type(error).__name__ in ("CommError", "WandbApiFailedError") and any(
            text in message for text in ("timed out", "timeout", "connection reset", "connection refused", "eof")
        ):
            return True
        error = error.__cause__ or error.__context__
    return False


def retry_wandb(operation, action, *, reset=None):
    """Retry every failed operation, up to ten attempts by default.

    Delays grow by 1.5 each retry, capped at 30 seconds by default.
    Configuration/data errors propagate after the final attempt.

    ``reset`` is only for initialization, before a run is active. Never tear
    down the training run merely because one log call failed.
    """
    attempts = int(os.environ.get("VERL_WANDB_MAX_ATTEMPTS", "10"))
    delay = float(os.environ.get("VERL_WANDB_RETRY_DELAY", "2"))
    max_delay = max(delay, float(os.environ.get("VERL_WANDB_RETRY_MAX_DELAY", "30")))
    if attempts < 1 or delay < 0:
        raise ValueError("W&B retry attempts must be positive and retry delay nonnegative")
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as error:
            # Raw SDK messages can contain credentials or signed upload URLs.
            logger.warning("W&B %s attempt %d/%d failed (%s)", operation, attempt, attempts, type(error).__name__)
            if attempt == attempts:
                if not is_retryable_wandb_error(error):
                    raise
                raise WandbRetryExhausted(f"W&B {operation} failed after {attempts} attempts") from error
            if reset is not None:
                reset()
            time.sleep(delay)
            delay = min(delay * 1.5, max_delay)


def save_wandb_fallback(data, step, *, kind="metrics"):
    """Keep synchronously rejected records alongside W&B's local run files.

    This JSONL is a recovery record, not a W&B SDK file that ``wandb sync``
    automatically imports. Background uploads remain the SDK's responsibility.
    """
    path = Path(os.environ.get("WANDB_DIR", "wandb")) / "verl-wandb-fallback.jsonl"
    record = orjson.dumps(
        {"kind": kind, "step": step, "data": data},
        option=orjson.OPT_SERIALIZE_NUMPY,
        default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value),
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab") as stream:
            stream.write(record + b"\n")
        logger.warning("W&B retries exhausted; saved %s at step %s to %s", kind, step, path)
    except OSError as error:
        logger.warning("Could not save W&B fallback record (%s)", type(error).__name__)


def log_wandb(wandb, data, step, *, fallback=None):
    """Queue metrics; Table callers must also queue construction and mutation."""
    # Metrics dictionaries may be reused by the trainer on subsequent steps.
    data = dict(data)
    return submit_wandb(lambda: _log_wandb(wandb, data, step, fallback=fallback))


def _log_wandb(wandb, data, step, *, fallback=None):
    """Retry only the log call, never append Table rows again on retry."""
    try:
        retry_wandb("log", lambda: wandb.log(data=data, step=step))
        return True
    except WandbRetryExhausted:
        save_wandb_fallback(
            data if fallback is None else fallback, step, kind="metrics" if fallback is None else "table"
        )
        return False
