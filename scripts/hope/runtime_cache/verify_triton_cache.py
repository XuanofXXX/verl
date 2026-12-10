"""Check this checkout's installed startup hook and concurrent publication on its actual filesystem."""

import json
import multiprocessing
import os
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".cache/triton"


def probe(**overrides):
    env = os.environ.copy()
    for key in ("TRITON_CACHE_DIR", "TRITON_CACHE_MANAGER", "VERL_SKIP_RUNTIME_CACHE_ISOLATION"):
        env.pop(key, None)
    env.update(overrides)
    code = """
import json, os, triton
print(json.dumps([triton.knobs.cache.dir, os.environ.get('TRITON_CACHE_MANAGER'),
                  os.environ.get('TORCHINDUCTOR_CACHE_DIR')]))
"""
    return json.loads(subprocess.check_output([sys.executable, "-B", "-c", code], cwd="/tmp", env=env))


def main():
    from triton.runtime.cache import get_cache_manager

    expected = [str(CACHE), "_verl_triton_files:PersistentCache"]
    first, second = probe(), probe()
    assert first[:2] == second[:2] == expected
    assert first[2] and second[2] and first[2] != second[2]
    for old in ("/tmp/verl-runtime-cache-old/triton", "/tmp/verl-qwen35-cache-old/triton"):
        assert probe(TRITON_CACHE_DIR=old)[:2] == expected
    assert probe(VERL_SKIP_RUNTIME_CACHE_ISOLATION="1")[:2] == expected
    assert probe(TRITON_CACHE_DIR="/tmp/custom-triton")[:2] == ["/tmp/custom-triton", None]
    assert probe(TRITON_CACHE_MANAGER="custom:Manager")[1] == "custom:Manager"

    key = uuid.uuid4().hex
    manager = get_cache_manager(key)
    assert manager.shared and Path(manager.cache_dir).parent == CACHE
    ctx = multiprocessing.get_context("fork")
    barrier = ctx.Barrier(8)
    path = Path(manager.cache_dir) / "probe"

    def publish(i):
        barrier.wait(timeout=20)
        manager.put(bytes([i]) * 65536, path.name)
        barrier.wait(timeout=20)
        winner = path.read_bytes()
        assert winner in [bytes([j]) * 65536 for j in range(8)]
        manager.put(b"replacement", path.name)
        assert path.read_bytes() == winner

    workers = [ctx.Process(target=publish, args=(i,)) for i in range(8)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert all(worker.exitcode == 0 for worker in workers)
    path.unlink()
    path.parent.rmdir()
    print("Startup, isolation, overrides and 8 concurrent publishers passed")


if __name__ == "__main__":
    main()
