# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Bounded evaluator diagnostics; never log test data or generated source."""

import fcntl
import json
import logging
import os
import socket
import threading
import time
import uuid

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
HEARTBEAT_SECONDS = 30


class EvaluationDiagnostics:
    def __init__(self, metadata=None):
        self.started = time.monotonic()
        self.state = {
            **(metadata or {}),
            "request_id": uuid.uuid4().hex[:12],
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "thread_id": threading.get_ident(),
            "phase": "queued",
        }
        self.lock = threading.Lock()
        self.stopped = threading.Event()
        self.thread = None

    def update(self, **fields):
        with self.lock:
            self.state.update(fields)
            self.state["progress_at"] = time.time()

    def _snapshot(self, **fields):
        with self.lock:
            elapsed = time.monotonic() - self.started
            snapshot = {**self.state, "elapsed_seconds": round(elapsed, 3), "reported_at": time.time(), **fields}
            if "slot" in self.state:
                snapshot["execution_seconds"] = round(elapsed - self.state["queue_seconds"], 3)
            if "progress_at" in self.state:
                snapshot["progress_age_seconds"] = round(time.time() - self.state["progress_at"], 3)
        return snapshot

    def emit(self, event, *, warning=False, **fields):
        snapshot = self._snapshot(**fields)
        (logger.warning if warning else logger.info)(
            "CodeContests evaluator %s %s", event, json.dumps(snapshot, default=str, ensure_ascii=True)
        )
        return snapshot

    def _heartbeat(self, slot):
        self._write_slot(slot, self._snapshot())

    def _write_slot(self, slot, snapshot):
        # The lock inode stays in place. Readers tolerate a partially written snapshot.
        try:
            slot.seek(0)
            slot.truncate()
            slot.write(json.dumps(snapshot, default=str))
            slot.flush()
        except OSError:
            logger.warning("CodeContests evaluator metadata write failed request_id=%s", self.state["request_id"])

    def start(self, slot, index):
        self.update(slot=index, phase="acquired", queue_seconds=time.monotonic() - self.started)
        self._write_slot(slot, self._snapshot())

        def heartbeat():
            while not self.stopped.wait(HEARTBEAT_SECONDS):
                self._heartbeat(slot)

        self.thread = threading.Thread(target=heartbeat, daemon=True, name="codecontests-diagnostics")
        self.thread.start()

    def stop(self, slot):
        self.stopped.set()
        if self.thread is not None:
            self.thread.join()
        self.emit("released")
        try:
            slot.seek(0)
            slot.truncate()
            slot.flush()
        except OSError:
            logger.warning("CodeContests evaluator metadata cleanup failed request_id=%s", self.state["request_id"])

    def holders(self, directory, concurrency):
        """Probe flock ownership so crashed owners' stale metadata is ignored."""
        for index in range(concurrency):
            try:
                with (directory / f"slot-{index}.lock").open("r+") as slot:
                    try:
                        fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        try:
                            owner = json.loads(slot.read(8192))
                        except (ValueError, OSError):
                            owner = {"metadata": "unavailable"}
                        self.emit("slot_holder", warning=True, holder_slot=index, holder=owner)
                    else:
                        fcntl.flock(slot, fcntl.LOCK_UN)
            except OSError:
                continue
