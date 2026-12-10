"""Two-node benchmark of verl checkpoint transports on already-exported BF16 weights."""

import argparse
import asyncio
import json
import os
import socket
import statistics
import time
import traceback
from pathlib import Path

import ray
import torch
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from verl.checkpoint_engine import CheckpointEngineRegistry

BACKENDS = ("nccl", "nixl", "mooncake", "kimi_ckpt_engine")
TENSORS = 128
TENSOR_BYTES = 32 << 20
PAYLOAD_BYTES = TENSORS * TENSOR_BYTES
BUCKET_BYTES = 512 << 20
GPUS_PER_NODE = 8


@ray.remote(num_gpus=1, num_cpus=1, max_restarts=0)
class Worker:
    def __init__(self, backend, rank):
        self.sender = rank < GPUS_PER_NODE
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        os.environ.update(RANK=str(rank), LOCAL_RANK="0", WORLD_SIZE=str(2 * GPUS_PER_NODE))
        torch.cuda.set_device(0)
        self.engine = CheckpointEngineRegistry.new(backend, bucket_size=BUCKET_BYTES, is_master=rank == 0)
        self.weights = {
            f"weight_{i}": torch.empty(TENSOR_BYTES // 2, dtype=torch.bfloat16, device="cuda")
            for i in range(TENSORS)
        }

    def describe(self):
        return (socket.gethostname(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))

    def reset(self, step):
        for i, tensor in enumerate(self.weights.values()):
            tensor.fill_(i + step if self.sender else -1)
        torch.cuda.synchronize()

    def prepare(self):
        return self.engine.prepare()

    def connect(self, kwargs):
        self.engine.init_process_group(**kwargs)

    def transfer(self, step):
        async def run():
            if self.sender:
                await self.engine.send_weights(iter(self.weights.items()), global_steps=step)
            else:
                seen = set()
                async for name, weight in self.engine.receive_weights(global_steps=step):
                    target = self.weights[name]
                    if name in seen or weight.shape != target.shape or weight.dtype != target.dtype:
                        raise ValueError(f"Invalid received tensor {name}: {weight.shape} {weight.dtype}")
                    target.copy_(weight)
                    seen.add(name)
                if seen != self.weights.keys():
                    raise ValueError(f"Missing tensors: {self.weights.keys() - seen}")
            torch.cuda.synchronize()

        self.loop.run_until_complete(run())

    def finalize(self):
        self.engine.finalize()

    def verify(self, step):
        if not self.sender:
            checks = [tensor.eq(i + step).all() for i, tensor in enumerate(self.weights.values())]
            if not torch.stack(checks).all().item():
                raise ValueError(f"Weight mismatch in step {step}")


def fetch(refs):
    return ray.get(refs, timeout=240)


def select_nodes(head_ip):
    deadline = time.monotonic() + 180
    while time.monotonic() < deadline:
        nodes = [n for n in ray.nodes() if n["Alive"] and n["Resources"].get("GPU", 0) >= GPUS_PER_NODE]
        if len(nodes) == 2 and any(n["NodeManagerAddress"] == head_ip for n in nodes):
            return sorted(nodes, key=lambda n: n["NodeManagerAddress"] != head_ip)
        time.sleep(2)
    raise RuntimeError(f"Expected two 8-GPU nodes including head {head_ip}, got {nodes}")


def measure(backend, nodes):
    engine = CheckpointEngineRegistry.get(backend)
    workers = []
    samples = []
    try:
        for node in nodes:
            strategy = NodeAffinitySchedulingStrategy(node_id=node["NodeID"], soft=False)
            for _ in range(GPUS_PER_NODE):
                workers.append(Worker.options(scheduling_strategy=strategy).remote(backend, len(workers)))
        hardware = fetch([w.describe.remote() for w in workers])
        print(f"{backend}: {hardware}", flush=True)
        for step in range(4):  # warm up once, then report three measured rounds
            fetch([w.reset.remote(step) for w in workers])
            start = time.perf_counter()
            metadata = fetch([w.prepare.remote() for w in workers])
            groups = engine.build_topology(GPUS_PER_NODE, GPUS_PER_NODE, metadata)
            refs = []
            for group, members in zip(groups, (workers[:GPUS_PER_NODE], workers[GPUS_PER_NODE:]), strict=True):
                for index, worker in enumerate(members):
                    kwargs = {k: values[index] for k, values in group.items() if k != "method"}
                    refs.append(worker.connect.remote(kwargs))
            fetch(refs)
            transfer_start = time.perf_counter()
            fetch([w.transfer.remote(step) for w in workers])
            transfer_seconds = time.perf_counter() - transfer_start
            fetch([w.finalize.remote() for w in workers])
            total_seconds = time.perf_counter() - start
            fetch([w.verify.remote(step) for w in workers])
            sample = {"step": step, "total_s": total_seconds, "transfer_s": transfer_seconds}
            print(f"{backend} verified: {sample}", flush=True)
            samples.append(sample)
    finally:
        for worker in workers:
            ray.kill(worker, no_restart=True)
    measured = samples[1:]
    total = statistics.median(s["total_s"] for s in measured)
    transfer = statistics.median(s["transfer_s"] for s in measured)
    return {
        "status": "ok", "hardware": hardware, "payload_bytes_per_receiver": PAYLOAD_BYTES,
        "bucket_bytes": BUCKET_BYTES, "warmup": samples[0], "samples": measured,
        "median_total_s": total, "median_transfer_s": transfer,
        "logical_GiB_per_s": PAYLOAD_BYTES / (1 << 30) / total,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ray.init(address=args.address)
    try:
        nodes = select_nodes(socket.gethostbyname(args.address.rsplit(":", 1)[0]))
        results = {}
        for backend in BACKENDS:
            try:
                results[backend] = measure(backend, nodes)
            except Exception:
                results[backend] = {"status": "failed", "error": traceback.format_exc()}
                print(results[backend]["error"], flush=True)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(results, indent=2) + "\n")
            tmp.replace(args.output)
        return int(any(r["status"] != "ok" for r in results.values()))
    finally:
        ray.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
