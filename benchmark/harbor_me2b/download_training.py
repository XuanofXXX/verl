"""Download a pinned Harbor package dataset with bounded concurrency and resumable receipts."""

import argparse
import asyncio
import json
import tarfile
import tempfile
from pathlib import Path

import httpx
from harbor.auth import client as auth_client
from harbor.models.registry import DatasetMetadata
from harbor.registry.client.package import PackageDatasetClient
from harbor.storage.supabase import SupabaseStorage
from harbor.tasks.client import TaskClient

from examples.tmax.tasks import task_digest


def unpack(archive, source, target):
    source.mkdir()
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(source, filter="data")
    digest = task_digest(source)
    if target.exists():
        if task_digest(target) != digest:
            raise ValueError(f"Existing task differs from pinned download: {target}")
    else:
        source.rename(target)
    return digest


async def download(args):
    args.output.mkdir(parents=True, exist_ok=True)
    # The company proxy can close HTTP/2 connections during large concurrent batches.
    # Inject an HTTP/1 transport for this process only; keep installed Harbor untouched.
    original = auth_client.acreate_client
    async with httpx.AsyncClient(http2=False, timeout=120) as transport:

        async def create(url, key, options=None):
            options.httpx_client = transport
            return await original(url, key, options)

        auth_client.acreate_client = create
        metadata_path = args.output / "dataset.json"
        client = PackageDatasetClient()
        if metadata_path.exists():
            metadata = DatasetMetadata.model_validate_json(metadata_path.read_text())
        else:
            metadata = await client.get_dataset_metadata(args.dataset)
            metadata_path.write_text(metadata.model_dump_json(indent=2))
        print(f"Pinned {metadata.name}@{metadata.version}: {len(metadata.task_ids)} tasks", flush=True)
        receipts_dir = args.output / ".receipts"
        receipts_dir.mkdir(exist_ok=True)
        semaphore = asyncio.Semaphore(args.workers)
        completed, errors = 0, {}

        async def one(task_id):
            nonlocal completed
            async with semaphore:
                receipt = receipts_dir / f"{task_id.name}.json"
                target = args.output / task_id.name
                if receipt.exists() and target.is_dir():
                    saved = json.loads(receipt.read_text())
                    current = await asyncio.to_thread(task_digest, target)
                    if saved["ref"] == task_id.ref and current == saved["task_sha256"]:
                        completed += 1
                        return
                for attempt in range(4):
                    try:
                        # Stage atomically: Harbor export otherwise treats partially extracted dirs as cached.
                        with tempfile.TemporaryDirectory(dir=args.output, prefix=".download-") as temp:
                            resolved = await TaskClient()._resolve_package_version(task_id)
                            archive = Path(temp) / "task.tar.gz"
                            await SupabaseStorage().download_file(resolved.archive_path, archive)
                            digest = await asyncio.to_thread(unpack, archive, Path(temp) / "task", target)
                        receipt.write_text(json.dumps({"ref": task_id.ref, "task_sha256": digest}))
                        completed += 1
                        if completed % 100 == 0:
                            print(f"Downloaded {completed}/{len(metadata.task_ids)}", flush=True)
                        return
                    except Exception as exc:
                        if attempt == 3:
                            errors[task_id.name] = f"{type(exc).__name__}: {exc}"
                        else:
                            await asyncio.sleep(2**attempt)

        try:
            await asyncio.gather(*(one(task) for task in metadata.task_ids))
            await client.download_dataset_files(metadata, output_dir=args.output)
        finally:
            auth_client.acreate_client = original
        (args.output / "download-status.json").write_text(
            json.dumps(
                {
                    "completed": completed,
                    "total": len(metadata.task_ids),
                    "errors": errors,
                },
                indent=2,
            )
        )
        print(f"Completed {completed}/{len(metadata.task_ids)}, failures={len(errors)}", flush=True)
        if errors:
            raise RuntimeError("Some tasks failed; rerun to resume, see download-status.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="tmax/TMax-15K-Harbor@latest")
    parser.add_argument("--output", type=Path, default=Path("data/tmax_tasks/TMax-15K-Harbor"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    asyncio.run(download(args))
