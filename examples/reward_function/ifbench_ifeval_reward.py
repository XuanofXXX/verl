"""Official-format validation reward for IFEval and IFBench.

IFEval uses the lightweight rules in :mod:`ifeval_reward`.  IFBench delegates
to the verifier shipped in ``data/IFBench`` and consequently needs its runtime
dependencies (see ``data/IFBench/requirements.txt``) installed in ``.venv``.
"""

from __future__ import annotations

import ast
import importlib
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

_IFBENCH_DIR = Path(__file__).resolve().parents[2] / "data" / "IFBench"
_IFEVAL_REWARD_PATH = Path(__file__).with_name("ifeval_reward.py")


def _install_nltk_download_guard():
    """Make ``nltk.download`` a no-op when the data already exists locally.

    IFBench's evaluator calls ``nltk.download(...)`` unconditionally inside
    ``build_description`` (per sample, per constraint).  ``nltk.download``
    always fetches the remote package index first -- even when the data is
    already present under ``NLTK_DATA`` -- and on proxied clusters nltk's
    pathsec SSRF guard refuses the fetch, spamming "[nltk_data] Error
    loading ..." for every call.  Only fall through to a real download when
    the resource is genuinely missing locally.
    """
    import nltk

    if getattr(nltk.download, "_verl_guarded", False):
        return
    original_download = nltk.download

    def _download_if_missing(info_or_id, *args, **kwargs):
        if isinstance(info_or_id, str):
            for subdir in ("tokenizers", "taggers", "corpora", "chunkers", "misc"):
                try:
                    nltk.data.find(f"{subdir}/{info_or_id}")
                    return True
                except LookupError:
                    continue
        return original_download(info_or_id, *args, **kwargs)

    _download_if_missing._verl_guarded = True
    nltk.download = _download_if_missing


_install_nltk_download_guard()


@lru_cache(maxsize=1)
def _load_ifeval_score():
    # Custom reward files are loaded by path under an anonymous module name,
    # so sibling modules are not necessarily importable through sys.path.
    spec = importlib.util.spec_from_file_location("_verl_ifeval_reward", _IFEVAL_REWARD_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute_score


def _ifbench_registry():
    # The released evaluator imports ``instructions_registry`` as a top-level
    # module, therefore its own directory (not the repository root) is needed.
    if str(_IFBENCH_DIR) not in sys.path:
        sys.path.insert(0, str(_IFBENCH_DIR))
    try:
        return importlib.import_module("instructions_registry").INSTRUCTION_DICT
    except ImportError as exc:  # Surface a useful, actionable startup failure.
        raise RuntimeError(
            "IFBench validation requires its official dependencies. Install them "
            "in the training .venv with: uv pip install -r data/IFBench/requirements.txt"
        ) from exc


def _score_ifbench(solution_str: str, ground_truth: str) -> dict[str, float]:
    spec = ast.literal_eval(ground_truth)
    results: list[bool] = []
    for instruction_id, kwargs in zip(spec["instruction_id_list"], spec["kwargs"], strict=True):
        instruction_cls = _ifbench_registry()[instruction_id]
        instruction = instruction_cls(instruction_id)
        # Match IFBench's strict evaluator: null fields are dropped before
        # construction, and prompt-dependent rules receive the original prompt.
        kwargs = {key: value for key, value in (kwargs or {}).items() if value is not None}
        instruction.build_description(**kwargs)
        if "prompt" in (instruction.get_instruction_args() or {}):
            instruction.build_description(prompt=spec.get("prompt", ""))
        results.append(bool(solution_str.strip()) and instruction.check_following(solution_str))
    passed, total = sum(results), len(results)
    score = passed / total if total else 0.0
    return {
        "score": score,
        "constraint_pass_rate": score,
        "all_constraints_passed": float(total > 0 and passed == total),
        "passed_constraints": float(passed),
        "num_constraints": float(total),
        "unsupported_or_malformed_count": 0,
    }


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info=None, **kwargs) -> dict[str, Any]:
    if str(data_source) == "ifbench":
        return _score_ifbench(solution_str, ground_truth)
    return _load_ifeval_score()(
        data_source=data_source,
        solution_str=solution_str,
        ground_truth=ground_truth,
        extra_info=extra_info,
        **kwargs,
    )
