"""One bounded pool per job. Only the coordinator owns and retires ME2B templates."""

import fcntl
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from me2b import Sandbox
from me2b.api.client.api.templates import delete_templates_template_id, get_templates
from me2b.api.client_sync import get_api_client
from me2b.connection_config import ConnectionConfig

from examples.tmax.configure_me2b import qualified_base
from harbor_me2b.build_training import build_task, probe_base, task_recipe

logger = logging.getLogger(__name__)


def inventory(client):
    response = get_templates.sync_detailed(client=client)
    if response.status_code != 200 or not isinstance(response.parsed, list):
        raise RuntimeError(f"Cannot list ME2B templates: HTTP {response.status_code}")
    return {row.template_id: row.to_dict() for row in response.parsed}


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


class PendingRetirement(RuntimeError):
    """Keep a failed build charged to the pool until its remote template is gone."""

    def __init__(self, mapping):
        super().__init__(f"Failed build still needs cleanup: {mapping.parent}")
        self.mapping = mapping


class Platform:
    def __init__(self, directory, base="ubuntu-22", shared_base=None, build_env=None, attempts=3, recipes=None):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = (self.root / ".owner.lock").open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.key = os.environ["E2B_API_KEY"]
        self.client = get_api_client(
            ConnectionConfig(api_key=self.key), require_api_key=True, require_access_token=False
        )
        self.base = base
        self.shared = json.loads(Path(shared_base).read_text()) if shared_base else None
        self.env = build_env or {}
        self.attempts = attempts
        self.recipes = recipes
        for record in self.root.glob("tmax-pool-*/owned.json"):
            if not self.retire(record.with_name("templates.json")):
                raise RuntimeError(f"Previous pool still has live sandboxes: {record}")
        self.base_env = probe_base(base, self.key)
        self.initial = inventory(self.client)
        if self.shared:
            row = self.initial.get(self.shared["template"], {})
            if (
                not self.shared.get("verified")
                or self.shared["alias"] not in row.get("aliases", [])
                or (row.get("buildID") != self.shared["build_id"] or row.get("buildStatus") != "ready")
            ):
                raise ValueError("Shared base is missing or changed; verify the base manifest")

    def build(self, task, digest):
        shared = self.shared
        if self.recipes is not None:
            shared = qualified_base(task, digest, self.recipes[task.name], self.base, shared, self.env)
        recipe = task_recipe(task, self.base, shared)
        if recipe[0] != digest:
            raise ValueError(f"Task changed since qualification: {task}")
        alias = "tmax-pool-" + uuid4().hex[:24]
        directory = self.root / alias
        directory.mkdir()
        owned = directory / "owned.json"
        registered = None

        def record(entry):
            nonlocal registered
            match = re.search(r"Template created with ID: (\S+), Build ID: (\S+)", entry.message)
            if match:
                template, build = match.groups()
                if template in self.initial or (registered and registered != template):
                    raise RuntimeError("Unexpected template identity during registration")
                registered = template
                save(owned, dict(alias=alias, template=template, build_id=build))

        try:
            report = build_task(
                task, recipe, self.base_env, self.env, alias, self.key, self.attempts, directory / "build.log", record
            )
            if registered != report["template"]:
                raise RuntimeError(f"Missing template registration for {alias}")
            save(directory / "templates.json", {task.name: report})
            return directory / "templates.json"
        except BaseException as failure:
            if owned.exists():
                mapping = directory / "templates.json"
                try:
                    retired = self.retire(mapping)
                except Exception as exc:
                    raise PendingRetirement(mapping) from exc
                if not retired:
                    raise PendingRetirement(mapping) from failure
            raise

    def close(self):
        self.lock.close()

    def available(self, mapping):
        entry = json.loads((mapping.parent / "owned.json").read_text())
        row = inventory(self.client).get(entry["template"], {})
        return row.get("buildID") == entry["build_id"] and row.get("buildStatus") == "ready"

    def retire(self, mapping):
        directory = mapping.parent
        owned = directory / "owned.json"
        entry = json.loads(owned.read_text())
        alias, template = entry["alias"], entry["template"]
        if directory.name != alias or not re.fullmatch(r"tmax-pool-[0-9a-f]{24}", alias):
            raise ValueError("Invalid pool ownership record")
        row = inventory(self.client).get(template)
        if row is not None:
            if row.get("aliases") != [alias] or row.get("buildID") != entry["build_id"]:
                raise RuntimeError(f"Refusing to retire changed template {template}")
            pages = Sandbox.list(api_key=self.key)
            while pages.has_next:
                if any(item.template_id == template for item in pages.next_items()):
                    return False
            response = delete_templates_template_id.sync_detailed(template, client=self.client)
            if response.status_code not in (200, 204, 404) or template in inventory(self.client):
                raise RuntimeError(f"Could not confirm retirement of {template}: HTTP {response.status_code}")
        logger.info("retired template=%s", template)
        owned.rename(directory / "retired.json")
        return True


@dataclass
class Slot:
    future: Future
    users: int = 0
    prefetched: bool = False
    origin: str = "demand"
    checked: float = 0.0


class TemplatePool:
    """A slot covers building, ready and leased states. Demand can displace unused prefetches."""

    def __init__(self, platform, capacity, workers):
        if min(capacity, workers) < 1:
            raise ValueError("Pool capacity and build concurrency must be positive")
        self.platform = platform
        self.capacity = capacity
        self.workers = workers
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.changed = threading.Condition()
        self.slots = OrderedDict()
        self.closed = False
        self.pending = OrderedDict()
        self.waiting = 0
        self.dispatcher = threading.Thread(target=self._prefetch_loop, daemon=True)
        self.dispatcher.start()

    def _build(self, task, digest):
        start = time.monotonic()
        path = self.platform.build(task, digest)
        logger.info("built task=%s seconds=%.3f mapping=%s", task.name, time.monotonic() - start, path)
        return path

    def _finished(self, future):
        with self.changed:
            if future.exception():
                logger.error("Template build failed: %s", future.exception())
            self.changed.notify_all()

    def _retire(self, slot):
        error = slot.future.exception()
        if isinstance(error, PendingRetirement):
            return self.platform.retire(error.mapping)
        return error is not None or self.platform.retire(slot.future.result())

    def _make_room(self, speculative):
        if len(self.slots) < self.capacity:
            return True
        for key, slot in self.slots.items():
            if slot.users or not slot.future.done():
                continue
            if speculative and slot.prefetched and not slot.future.exception():
                continue
            if not self._retire(slot):
                continue
            logger.info("evicted digest=%s", key)
            del self.slots[key]
            return True
        return False

    def _start(self, task, digest, speculative):
        busy = sum(not slot.future.done() for slot in self.slots.values())
        if busy >= self.workers or not self._make_room(speculative):
            return None
        future = self.executor.submit(self._build, Path(task), digest)
        slot = self.slots[digest] = Slot(future, prefetched=speculative, origin="prefetch" if speculative else "demand")
        future.add_done_callback(self._finished)
        return slot

    def prefetch(self, task, digest):
        with self.changed:
            if not self.closed and digest not in self.slots and len(self.pending) < self.capacity:
                self.pending[digest] = task
                self.changed.notify_all()

    def _prefetch_loop(self):
        with self.changed:
            while not self.closed:
                if not self.pending or self.waiting:
                    self.changed.wait()
                    continue
                digest, task = next(iter(self.pending.items()))
                try:
                    if digest not in self.slots and not self._start(task, digest, True):
                        self.changed.wait(2)
                        continue
                except Exception:
                    logger.exception("Speculative build failed for %s", digest)
                self.pending.pop(digest, None)

    def _reserve(self, task, digest, deadline):
        with self.changed:
            existing = self.slots.get(digest)
            if existing and existing.future.done() and not existing.future.exception():
                arrival = "ready"
            elif existing:
                arrival = "building"
            elif digest in self.pending:
                arrival = "queued"
            else:
                arrival = "miss"
            self.waiting += 1
            self.pending.pop(digest, None)
            try:
                while not self.closed:
                    slot = self.slots.get(digest)
                    if slot and not slot.users and slot.future.done():
                        if slot.future.exception():
                            if not self._retire(slot):
                                raise RuntimeError(f"Failed build still in use: {task}")
                            del self.slots[digest]
                            slot = None
                        elif time.monotonic() - slot.checked > 30:
                            mapping = slot.future.result()
                            if self.platform.available(mapping):
                                slot.checked = time.monotonic()
                            elif self.platform.retire(mapping):
                                del self.slots[digest]
                                arrival = "miss"
                                slot = None
                            else:
                                raise RuntimeError(f"Unavailable template still in use: {mapping}")
                    if not slot:
                        slot = self._start(task, digest, False)
                    if slot:
                        self.slots.move_to_end(digest)
                        slot.users += 1
                        slot.prefetched = False
                        return slot, arrival
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(f"Waiting for a free template slot for {task}")
                    self.changed.wait(min(remaining, 2))
                raise RuntimeError("Template pool is closing")
            finally:
                self.waiting -= 1
                self.changed.notify_all()

    @contextmanager
    def acquire(self, task, digest, timeout=900):
        start = time.monotonic()
        slot, arrival = self._reserve(task, digest, start + timeout)
        try:
            mapping = slot.future.result(timeout=max(0, timeout - (time.monotonic() - start)))
            logger.info(
                "leased task=%s wait_seconds=%.3f arrival=%s origin=%s",
                Path(task).name,
                time.monotonic() - start,
                arrival,
                slot.origin,
            )
            yield mapping
        finally:
            with self.changed:
                slot.users -= 1
                self.changed.notify_all()

    def stop_accepting(self):
        with self.changed:
            self.closed = True
            self.pending.clear()
            self.changed.notify_all()

    def close(self):
        self.stop_accepting()
        self.dispatcher.join()
        self.executor.shutdown(wait=True)
        with self.changed:
            for key, slot in list(self.slots.items()):
                if slot.users:
                    continue
                try:
                    if self._retire(slot):
                        del self.slots[key]
                except Exception:
                    logger.exception("Could not retire %s", key)
            if self.slots:
                raise RuntimeError(f"Templates still pending cleanup: {list(self.slots)}")
            self.platform.close()
