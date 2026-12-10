"""Run the four local inference variants sequentially on one selected GPU."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=["evaluate", "probe"])
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--root", default="output/router_analysis_20261116")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = root / "local_inference"
    output.mkdir(exist_ok=True)
    lock = (output / f"{args.kind}.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lock.write(str(os.getpid()) + "\n")
    lock.flush()
    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        OMP_NUM_THREADS="4",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        LD_LIBRARY_PATH="/usr/local/conda/lib" + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else ""),
    )
    module = "scripts.analysis.ling3_local_eval" if args.kind == "evaluate" else "scripts.analysis.ling3_router_probe"
    results = output / ("eval" if args.kind == "evaluate" else "probe")
    results.mkdir(exist_ok=True)
    completed = []

    def status(state, variant=None, error=None):
        record = dict(
            state=state,
            kind=args.kind,
            gpu=args.gpu,
            pid=os.getpid(),
            variant=variant,
            completed=completed,
            unix_time=time.time(),
            error=error,
        )
        path = output / f"{args.kind}_status.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2) + "\n")
        tmp.replace(path)
        print(json.dumps(record), flush=True)

    variant = None
    try:
        for variant in ("B75_R75", "B75_R0", "B0_R0", "B0_R75"):
            complete = results / variant / ("summary.json" if args.kind == "evaluate" else "complete.json")
            if complete.exists():
                completed.append(variant)
                continue
            if (results / variant).exists():
                raise RuntimeError(f"Incomplete existing output needs inspection: {results / variant}")
            status("running", variant)
            command = [
                sys.executable,
                "-m",
                module,
                "evaluate" if args.kind == "evaluate" else "capture",
                "--variant",
                variant,
                "--models",
                str(root / "models"),
                "--output",
                str(results / variant),
                "--gpu-memory-utilization",
                "0.30",
                "--kv-cache-memory-bytes",
                str(4 * 1024**3),
            ]
            if args.kind == "probe":
                command += ["--corpus", str(root / "probe/corpus.jsonl")]
            else:
                command += ["--concurrency", "8"]
            with (output / f"{args.kind}_{variant}.log").open("w") as log:
                subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not complete.exists():
                raise RuntimeError(f"Missing completion record: {complete}")
            completed.append(variant)
            if args.kind == "evaluate":
                subprocess.run(
                    [sys.executable, "-m", module, "compare", "--results", str(results)], env=env, check=True
                )
        if args.kind == "probe":
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    module,
                    "compare",
                    "--results",
                    str(results),
                    "--corpus",
                    str(root / "probe/corpus.jsonl"),
                    "--output",
                    str(results / "routing_comparison.json"),
                ],
                env=env,
                check=True,
            )
        status("completed")
    except BaseException as exc:
        status("failed", variant, str(exc))
        raise


if __name__ == "__main__":
    main()
