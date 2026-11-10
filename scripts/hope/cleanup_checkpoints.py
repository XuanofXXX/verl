#!/usr/bin/env python3
"""Remove old training checkpoints from experiment directories.

For every ``<output>/<experiment>/checkpoint`` directory, retain only the
checkpoint directories named ``global_step_<number>`` with the two greatest
step numbers.  Other files and directories under ``checkpoint`` are left
untouched.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path


CHECKPOINT_NAME = re.compile(r"global_step_(\d+)")
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output"


def checkpoint_dirs(checkpoint_root: Path) -> list[tuple[int, Path]]:
    """Return recognized checkpoint directories ordered by training step."""
    checkpoints = []
    for child in checkpoint_root.iterdir():
        if not child.is_dir():
            continue
        match = CHECKPOINT_NAME.fullmatch(child.name)
        if match:
            checkpoints.append((int(match.group(1)), child))
    return sorted(checkpoints, key=lambda item: item[0])


def clean_checkpoint_root(checkpoint_root: Path, keep: int, dry_run: bool) -> int:
    checkpoints = checkpoint_dirs(checkpoint_root)
    stale_checkpoints = checkpoints[:-keep] if len(checkpoints) > keep else []

    if not stale_checkpoints:
        return 0

    print(f"{checkpoint_root}: keeping {', '.join(path.name for _, path in checkpoints[-keep:])}")
    for _, checkpoint in stale_checkpoints:
        action = "Would remove" if dry_run else "Removing"
        print(f"{action}: {checkpoint}")
        if not dry_run:
            shutil.rmtree(checkpoint)
    return len(stale_checkpoints)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Keep only the newest checkpoints in every output experiment."
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"output directory to scan (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--keep",
        type=int,
        default=2,
        help="number of newest checkpoints to retain per experiment (default: 2)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print checkpoint directories that would be removed without deleting them",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.keep < 1:
        print("--keep must be at least 1", file=sys.stderr)
        return 2
    if not args.output_dir.is_dir():
        print(f"Output directory does not exist: {args.output_dir}", file=sys.stderr)
        return 2

    removed = 0
    # Experiment directories may be symlinks to a shared output location.
    for experiment_dir in sorted(args.output_dir.iterdir()):
        checkpoint_root = experiment_dir / "checkpoint"
        if checkpoint_root.is_dir():
            removed += clean_checkpoint_root(checkpoint_root, args.keep, args.dry_run)

    verb = "Would remove" if args.dry_run else "Removed"
    print(f"{verb} {removed} old checkpoint(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
