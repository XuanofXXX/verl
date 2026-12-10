import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from harbor_me2b import template_pool as module


class FakePlatform:
    def __init__(self):
        self.built = []
        self.retired = []
        self.busy = set()
        self.missing = set()

    def close(self):
        pass

    def build(self, task, digest):
        self.built.append(digest)
        return Path(digest)

    def retire(self, mapping):
        if mapping in self.busy:
            return False
        self.retired.append(mapping.name)
        return True

    def available(self, mapping):
        return mapping not in self.missing


def wait_until(predicate):
    deadline = time.monotonic() + 4
    while not predicate():
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for the pool")
        time.sleep(0.01)


def test_dedup_lease_backpressure_and_rebuild():
    platform = FakePlatform()
    pool = module.TemplatePool(platform, 1, 2)
    try:
        pool.prefetch("a", "a")
        wait_until(lambda: platform.built == ["a"])
        with pool.acquire("a", "a"), pool.acquire("a", "a"):
            with pytest.raises(TimeoutError):
                with pool.acquire("b", "b", timeout=0.03):
                    pytest.fail("evicted an active lease")
            pool.prefetch("b", "b")
            assert not platform.retired
        wait_until(lambda: platform.built == ["a", "b"])
        with pool.acquire("a", "a"):
            assert platform.built == ["a", "b", "a"]
    finally:
        pool.close()
    assert platform.retired == ["a", "b", "a"]


def test_concurrent_miss_is_built_once():
    platform = FakePlatform()
    pool = module.TemplatePool(platform, 2, 2)
    barrier = threading.Barrier(8)

    def rollout(_):
        with pool.acquire("a", "a") as mapping:
            barrier.wait(timeout=4)
            return mapping

    try:
        with ThreadPoolExecutor(max_workers=8) as workers:
            assert list(workers.map(rollout, range(8))) == [Path("a")] * 8
        assert platform.built == ["a"]
    finally:
        pool.close()


def test_lru_skips_live_sandboxes_and_retries_failed_build(monkeypatch):
    platform = FakePlatform()
    pool = module.TemplatePool(platform, 2, 2)
    try:
        with monkeypatch.context() as patch:

            def fail(*args):
                raise ValueError("broken recipe")

            patch.setattr(platform, "build", fail)
            with pytest.raises(ValueError, match="broken recipe"), pool.acquire("a", "a"):
                pass
        for name in ["a", "b", "a", "c"]:
            with pool.acquire(name, name):
                pass
        assert platform.retired == ["b"]
        platform.busy.add(Path("a"))
        with pool.acquire("d", "d"):
            assert platform.retired == ["b", "c"]
        platform.busy.clear()
        platform.missing.add(Path("a"))
        pool.slots["a"].checked = 0
        with pool.acquire("a", "a"):
            assert platform.built.count("a") == 2
    finally:
        pool.close()


def test_retire_requires_ownership_and_no_remote_users(tmp_path, monkeypatch):
    alias = "tmax-pool-" + "a" * 24
    directory = tmp_path / alias
    directory.mkdir()
    (directory / "owned.json").write_text(json.dumps(dict(alias=alias, template="id", build_id="build")))
    platform = object.__new__(module.Platform)
    platform.client = None
    platform.key = "unused"
    remote = {"id": dict(aliases=["foreign"], buildID="build")}
    monkeypatch.setattr(module, "inventory", lambda _: remote)
    mapping = directory / "templates.json"
    with pytest.raises(RuntimeError, match="changed template"):
        platform.retire(mapping)
    remote["id"]["aliases"] = [alias]
    pages = SimpleNamespace(has_next=True, next_items=lambda: [SimpleNamespace(template_id="id")])
    monkeypatch.setattr(module.Sandbox, "list", lambda **kwargs: pages)
    assert not platform.retire(mapping)
    pages.has_next = False

    def delete(template, client):
        del remote[template]
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(module.delete_templates_template_id, "sync_detailed", delete)
    assert platform.retire(mapping)
    assert (directory / "retired.json").exists()


def test_failed_registration_still_counts_against_capacity(monkeypatch):
    platform = FakePlatform()
    pool = module.TemplatePool(platform, 1, 1)

    def fail(*args):
        raise module.PendingRetirement(Path("orphan"))

    try:
        with monkeypatch.context() as patch:
            patch.setattr(platform, "build", fail)
            with pytest.raises(module.PendingRetirement), pool.acquire("a", "a"):
                pass
        platform.busy.add(Path("orphan"))
        with pytest.raises(TimeoutError), pool.acquire("b", "b", timeout=0.02):
            pass
        assert not platform.built
        platform.busy.clear()
        with pool.acquire("b", "b"):
            assert platform.retired == ["orphan"]
    finally:
        pool.close()


def test_rebuild_preserves_qualified_base_when_both_match(tmp_path):
    (tmp_path / "environment").mkdir()
    (tmp_path / "environment/Dockerfile").write_text("FROM ubuntu:22.04")
    shared = dict(alias="tools", template="base-id", dockerfile_prefix="FROM ubuntu:22.04")
    entry = dict(status="success", task_sha256="a", company_base="ubuntu-22")
    assert module.qualified_base(tmp_path, "a", entry, "ubuntu-22", shared, {}) is None
    entry.update(company_base="tools", shared_base_template="base-id")
    assert module.qualified_base(tmp_path, "a", entry, "ubuntu-22", shared, {}) == shared
    with pytest.raises(ValueError, match="recipe changed"):
        module.qualified_base(tmp_path, "a", entry, "ubuntu-22", None, {})
