"""Run before the native stack's .pth hook and preserve only Triton's stable cache."""

import os
from pathlib import Path

requested = os.environ.get("TRITON_CACHE_DIR")

# Run the existing hook once, including its isolation of Inductor and other caches.
# Its own later .pth import is then a no-op, even after a native-stack reinstall.
import _verl_shared_cache_defaults  # noqa: E402,F401

root = Path(__file__).resolve().parents[3]
default = root / ".cache" / "triton"
path = Path(requested).expanduser() if requested else default
# Recognize generated paths from the native shell, older workers and ALFWorld.
# Leave user-supplied paths and explicitly isolated probe directories alone.
generated = path.parent.parent in (Path("/tmp"), root / ".cache" / "runtime") and path.parent.name.startswith(
    ("verl-runtime-cache-", "verl-qwen35-cache-")
)
if path.name == "triton" and generated:
    path = default
path = path.absolute()
os.environ["TRITON_CACHE_DIR"] = str(path)

manager = "_verl_triton_files:PersistentCache"
if path == default:
    os.environ.setdefault("TRITON_CACHE_MANAGER", manager)
elif os.environ.get("TRITON_CACHE_MANAGER") == manager:
    del os.environ["TRITON_CACHE_MANAGER"]
