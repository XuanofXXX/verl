"""Terminal-Bench validation rates, including sessions that produced no reward row."""

from pathlib import Path


def terminal_metrics(log_dir, step, expected_counts, sources, extras):
    source = "terminal_bench_2"
    sessions = {
        f"{uid}_{i}" for (dataset, uid), n in expected_counts.items() if dataset == source for i in range(n)
    }
    if not sessions:
        return {}
    prefix = f"val-aux/{source}"
    valid = sum(
        dataset == source and acc is not None
        for dataset, acc in zip(sources, extras.get("acc", [None] * len(sources)), strict=True)
    )
    metrics = {f"{prefix}/valid_return_rate": valid / len(sessions)}
    if log_dir:
        for phase in ("episode", "verifier"):
            folder = Path(log_dir) / "timeouts" / str(step) / phase
            count = sum(path.name in sessions for path in folder.glob("*"))
            metrics[f"{prefix}/{phase}_timeout_rate"] = count / len(sessions)
    return metrics
