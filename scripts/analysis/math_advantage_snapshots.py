"""Recover response summaries from V1 Math TransferQueue snapshots (Python 3.12)."""

import argparse
import collections
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np


class SnapshotReader(pickle._Unpickler):
    """Skip large unframed storage buffers, especially routed experts, without importing torch or Ray."""

    def __init__(self, file):
        super().__init__(file)
        self.file = file

    def find_class(self, module, name):
        allowed = {
            ("collections", "OrderedDict"): collections.OrderedDict,
            ("torch.storage", "_load_from_bytes"): lambda raw: raw,
            ("torch._utils", "_rebuild_tensor_v2"): lambda *args: args[:4],
            ("transfer_queue.controller", "DataPartitionStatus"): SimpleNamespace,
            ("transfer_queue.controller", "FieldMeta"): SimpleNamespace,
            ("torch", "Size"): tuple,
        }
        if (module, name) in allowed:
            return allowed[module, name]
        if module == "torch" and name in {
            "float32",
            "long",
            "int64",
            "bool",
            "int32",
            "int16",
            "uint8",
            "bfloat16",
            "float16",
            "int8",
        }:
            return name
        raise pickle.UnpicklingError(f"Unexpected snapshot type {module}.{name}")

    def load_binbytes(self):
        size = int.from_bytes(self.read(4), "little")
        if size >= 65536 and self._unframer.current_frame is None:
            self.append((self.file.tell(), size))
            self.file.seek(size, 1)
        else:
            self.append(self.read(size))

    dispatch = pickle._Unpickler.dispatch.copy()
    dispatch[pickle.BINBYTES[0]] = load_binbytes

    def tensor(self, record):
        raw, offset, shape, stride = record
        if isinstance(raw, tuple):
            pos, size = raw
            self.file.seek(pos)
            raw = self.file.read(size)
        # These snapshots use legacy CPU storages with the element count before the data.
        if b"FloatStorage\n" in raw[:200]:
            dtype = np.dtype("<f4")
        elif b"LongStorage\n" in raw[:200]:
            dtype = np.dtype("<i8")
        else:
            raise ValueError(raw[150:200])
        (length,) = shape
        size = length * dtype.itemsize
        if offset or stride != (1,) or int.from_bytes(raw[-size - 8 : -size], "little") != length:
            raise ValueError((offset, shape, stride, len(raw)))
        return np.frombuffer(raw, dtype=dtype, count=length, offset=len(raw) - size)


def extract(path):
    with (path / "controller_state.pkl").open("rb") as f:
        train = SnapshotReader(f).load()["partitions"]["train"]
    step = int(path.parent.name.split("_")[-1])
    rows = []
    for shard in sorted((path / "simple_storage").glob("su_*.pkl")):
        with shard.open("rb") as f:
            reader = SnapshotReader(f)
            fields = reader.load()["field_data"]
            for index, record in fields.get("advantages", {}).items():
                key = train.revert_keys_mapping[index]
                tag = train.custom_meta[index]
                mask = reader.tensor(fields["response_mask"][index]).astype(bool)
                adv = reader.tensor(record)[mask]
                assert len(adv) and np.all(adv == adv[0])
                rollout = reader.tensor(fields["rollout_log_probs"][index])[mask].astype(float)
                score = reader.tensor(fields["rm_scores"][index]).sum().item()
                row = dict(
                    uid=key,
                    score=score,
                    a=float(adv[0]),
                    n=len(adv),
                    lag=step - 1 - tag["max_global_steps"],
                    worst=step - 1 - tag["min_global_steps"],
                )
                for name, col in [("h", "old_log_probs"), ("replay", "r3_old_replay_log_probs")]:
                    if col not in fields:
                        continue
                    h = reader.tensor(fields[col][index])[mask] - rollout
                    row[name] = float(h.mean())
                    row[name + "2"] = float(h @ h / len(h))
                    if name == "h":
                        row["ratio_delta"] = float(np.expm1(h).mean())
                rows.append(row)
    run = path.parents[2]
    scores = {r["uid"]: r["score"] for r in rows}
    assert len(rows) == len(scores) == 256
    dump = run / "rollout_data" / f"{step}.jsonl"
    if dump.exists():
        with dump.open() as f:
            assert scores == {r["uid"]: r["score"] for r in map(json.loads, f)}
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["uid"].rsplit("_", 2)[0]].append(row)
    assert len(groups) == 16
    for group in groups.values():
        assert len(group) == 16
        reward = np.array([scores[r["uid"]] for r in group])
        np.testing.assert_allclose(
            [r["a"] for r in group], (reward - reward.mean()) / (reward.std(ddof=1) + 1e-6), atol=1e-5
        )
    return rows


def process(task):
    path, dest = task
    rows = extract(path)
    dest.write_text(json.dumps(rows, allow_nan=False))
    return f"{dest.name} {len(rows)}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    tasks = []
    for run in args.runs:
        for path in sorted(run.glob("checkpoint/global_step_*/transfer_queue")):
            dest = args.cache / f"{run.name[:11]}_{path.parent.name.split('_')[-1]}.json"
            if not dest.exists():
                tasks.append((path, dest))
    with ProcessPoolExecutor(args.workers) as pool:
        for status in pool.map(process, sorted(tasks, key=lambda t: -int(t[0].parent.name.split("_")[-1]))):
            print(status, flush=True)


if __name__ == "__main__":
    main()
