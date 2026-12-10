"""Publish immutable Triton artifacts without replacing files under concurrent readers."""

import os
import tempfile
from pathlib import Path

from triton.runtime.cache import FileCacheManager


class PersistentCache(FileCacheManager):
    def __init__(self, key, override=False, dump=False):
        super().__init__(key, override=override, dump=dump)
        root = Path(__file__).resolve().parents[3] / ".cache" / "triton"
        self.shared = not (override or dump) and Path(self.cache_dir).parent == root

    def put(self, data, filename, binary=True):
        if not self.shared:
            return super().put(data, filename, binary=binary)
        target = Path(self.cache_dir) / filename
        payload = data if isinstance(data, bytes) else str(data).encode()
        # Hard-link only a closed file. Concurrent writers cannot replace the
        # winner, and interrupted writers can leave only an unused temporary file.
        tmp = tempfile.NamedTemporaryFile(dir=self.cache_dir, delete=False)
        try:
            with tmp:
                tmp.write(payload)
            try:
                os.link(tmp.name, target)
            except FileExistsError:
                pass
        finally:
            os.unlink(tmp.name)
        return str(target)
