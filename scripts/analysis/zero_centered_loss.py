"""Compare old/rollout contributions in trusted Dec 2026 V1 queue snapshots."""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from math_advantage_snapshots import SnapshotReader

RUNS = {"Math": "1212_215552", "Math_R3": "1212_215734", "Code": "1215_191732", "Code_R3": "1215_191803"}


def summarize(job):
    run, step = job
    (root,) = Path("output").glob(RUNS[run] + "_*")
    path = root / "checkpoint" / f"global_step_{step}" / "transfer_queue"
    rows = []
    for shard in sorted((path / "simple_storage").glob("su_*.pkl")):
        with shard.open("rb") as file:
            reader = SnapshotReader(file)
            fields = reader.load()["field_data"]
            for idx in fields.get("advantages", {}):
                mask = reader.tensor(fields["response_mask"][idx]).astype(bool)

                def read(key, reader=reader, fields=fields, idx=idx, mask=mask):
                    return reader.tensor(fields[key][idx])[mask].astype(float)

                adv = read("advantages")
                assert len(adv) and np.all(adv == adv[0])
                old = read("old_log_probs")
                rollout = read("rollout_log_probs")
                replay = old if run.endswith("_R3") else read("r3_old_replay_log_probs")
                rows.append((adv, old - rollout, replay - rollout))
    assert len(rows) == 256
    a, h, fixed = map(np.concatenate, zip(*rows, strict=True))
    result = []
    for route, delta in [("actual", h), ("replay", fixed)]:
        if route == "replay" and run.endswith("_R3"):
            continue
        ratio_delta = np.expm1(delta)
        loss = -a * ratio_delta
        assert np.isfinite(loss).all()
        for sign, mask in [("+", a > 0), ("-", a < 0), ("active", a != 0), ("all", np.ones_like(a, dtype=bool))]:
            v = loss[mask]
            result.append(
                dict(
                    run=run,
                    step=step,
                    route=route,
                    sign=sign,
                    tokens=len(v),
                    mean=v.mean(),
                    abs_mean=np.abs(v).mean(),
                    positive=(v > 0).mean(),
                    p01=np.quantile(v, 0.01),
                    p99=np.quantile(v, 0.99),
                    ratio_delta=ratio_delta[mask].mean(),
                    log_rms=np.sqrt(np.mean(delta[mask] ** 2)),
                )
            )
    return result


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as pool:
        records = [
            row for batch in pool.map(summarize, [(r, int(s)) for r in RUNS for s in sys.argv[1:]]) for row in batch
        ]
    writer = csv.DictWriter(sys.stdout, fieldnames=records[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
