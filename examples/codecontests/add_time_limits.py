"""Copy prepared splits and restore per-problem limits from original local shards."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from examples.codecontests.prepare_data import local_shards
from examples.codecontests.time_limits import attach_time_limit, raw_time_limit_seconds


def restore(input_dir, raw_dir, output_dir, splits=("train", "valid", "test")):
    source, destination = Path(input_dir), Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"input_dir": str(source.resolve()), "raw_dir": str(Path(raw_dir).resolve()), "counts": {}}
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="cc-time-limits-") as work:
        temporary = Path(work)
        for split in splits:
            limits = {}
            index = 0
            for shard in local_shards(raw_dir, split):
                with pq.ParquetFile(shard) as raw:
                    for batch in raw.iter_batches(columns=["name", "time_limit"], use_threads=False):
                        for row in batch.to_pylist():
                            limits[index] = (row["name"], raw_time_limit_seconds(row["time_limit"]))
                            index += 1
            count = limited = 0
            original = source / f"{split}.parquet"
            with pq.ParquetFile(original) as prepared:
                with pq.ParquetWriter(temporary / original.name, prepared.schema_arrow) as writer:
                    for batch in prepared.iter_batches(batch_size=16, use_threads=False):
                        rows = batch.to_pylist()
                        for row in rows:
                            info = row["extra_info"]
                            name, seconds = limits[info["index"]]
                            if info["split"] != split or info["name"] != name:
                                raise ValueError(f"Original problem identity mismatch: {info['name']}")
                            attach_time_limit(row, seconds)
                            count += 1
                            limited += seconds is not None
                        writer.write_table(pa.Table.from_pylist(rows, schema=prepared.schema_arrow))
            with original.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            manifest["counts"][split] = {"problems": count, "with_time_limit": limited, "source_sha256": digest}
            print(f"{split}: {count} problems, {limited} with time limits", flush=True)
        manifest["policy"] = "original seconds+nanos; missing or zero uses existing execution defaults; tests unchanged"
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        temporary.rename(destination)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--raw-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    restore(args.input_dir, args.raw_dir, args.output_dir)
