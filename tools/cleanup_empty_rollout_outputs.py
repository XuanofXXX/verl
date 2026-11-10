#!/usr/bin/env python3
"""Remove immediate output subdirectories whose rollout_data directory is empty.

Preview by default; --delete removes the entire matching experiment directory,
including its logs and checkpoints. Missing rollout_data directories are skipped.
Only use --delete after the relevant training jobs have stopped: filesystem
checks cannot prevent a remote job from writing while its output is removed.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path


def has_empty_rollout(run: Path) -> bool:
    """Require real directories, and count hidden entries as nonempty too."""
    if run.is_symlink() or not run.is_dir():
        return False
    rollout = run / "rollout_data"
    if rollout.is_symlink() or not rollout.is_dir():
        return False
    with os.scandir(rollout) as entries:
        return next(entries, None) is None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "output",
        help="Output root; inspect only its immediate subdirectories (default: repo/output).",
    )
    parser.add_argument("--delete", action="store_true", help="Delete matching experiment directories.")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    if not root.is_dir() or root == Path(root.anchor):
        parser.error(f"Expected an output directory other than the filesystem root: {root}")

    matched = deleted = errors = 0
    for run in sorted(root.iterdir()):
        try:
            if not has_empty_rollout(run):
                continue
            matched += 1
            if not args.delete:
                print(f"WOULD DELETE {run}", flush=True)
                continue
            # Recheck just before removing; an earlier preview may be stale.
            if not has_empty_rollout(run):
                print(f"SKIPPED (changed) {run}", flush=True)
                continue
            shutil.rmtree(run)
            deleted += 1
            print(f"DELETED {run}", flush=True)
        except OSError as exc:
            errors += 1
            print(f"ERROR {run}: {exc}", file=sys.stderr, flush=True)

    print(f"Matched: {matched}; deleted: {deleted}; errors: {errors}")
    if not args.delete:
        print("Preview only. Add --delete to remove the entire matching experiment directories.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
