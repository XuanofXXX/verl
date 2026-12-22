# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Single-turn CodeContests training and LiveCodeBench code-generation evaluation."""

import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

TEST_TIMEOUT = 6


def _run_judge(judge, code, cases):
    if not judge.is_file():
        raise FileNotFoundError(f"Missing LiveCodeBench judge {judge}. Run the experiment script with --prepare-data.")
    with tempfile.TemporaryDirectory(prefix="livecodebench-") as directory:
        verdict = Path(directory) / "verdict"
        with subprocess.Popen(
            [sys.executable, "-I", "-B", str(Path(__file__).resolve()), str(judge.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            text=True,
            cwd=directory,
            start_new_session=True,
            env={"PATH": os.defpath, "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        ) as process:
            try:
                process.communicate(json.dumps([code, cases]), timeout=(TEST_TIMEOUT + 1) * len(cases["inputs"]) + 5)
            except subprocess.TimeoutExpired:
                return False
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if not verdict.exists():
                raise RuntimeError(f"LiveCodeBench judge failed to start (exit {process.returncode})")
            return process.returncode == 0 and verdict.read_text() == "passed"


def compute_score(
    data_source,
    solution_str,
    ground_truth,
    extra_info=None,
    *,
    livecodebench_judge,
    require_think_close=False,
    **kwargs,
):
    from examples.codecontests.local_reward import compute_score as codecontests_score
    from examples.codecontests.local_reward import evaluation_slot
    from examples.codecontests.local_scoring import extract_code, final_answer

    solution_str = final_answer(solution_str, require_think_close=require_think_close)

    if data_source in ("codecontests", "codecontests_valid", "codecontests_test"):
        return codecontests_score("codecontests", solution_str, ground_truth, extra_info, **kwargs)
    if data_source != "livecodebench_v6":
        raise ValueError(f"Unexpected code data source: {data_source}")
    code = extract_code(solution_str)
    if not code:
        return {"score": 0.0, "acc": 0.0}
    cases = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    if not cases["inputs"] or len(cases["inputs"]) != len(cases["outputs"]):
        raise ValueError("Expected nonempty, aligned LiveCodeBench inputs and outputs")
    with evaluation_slot(metadata={"scope": "livecodebench_v6", "index": (extra_info or {}).get("index")}):
        passed = _run_judge(Path(livecodebench_judge), code, cases)
    return {"score": float(passed), "acc": float(passed)}


if __name__ == "__main__":
    import resource
    import runpy

    import numpy as np

    run_test = runpy.run_path(sys.argv[1])["run_test"]
    code, cases = json.load(sys.stdin)
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 << 20, 8 << 20))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    # The upstream judge sets signal handlers and modifies builtins. Run it only in this child.
    with open("verdict", "w") as verdict:
        results, _ = run_test({"input_output": json.dumps(cases)}, test=code, timeout=TEST_TIMEOUT)
        passed = len(results) == len(cases["inputs"]) and all(isinstance(r, bool | np.bool_) and r for r in results)
        verdict.write("passed" if passed else "failed")
