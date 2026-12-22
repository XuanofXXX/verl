"""Pin task assets and shared upstream tooling together."""

import hashlib
from pathlib import Path

import tomllib

from examples.tmax.tasks import SYSTEM_PROMPT, task_digest


def inspect_task(task_dir, source_dir):
    task, source = Path(task_dir).resolve(), Path(source_dir).resolve()
    config = tomllib.loads((task / "task.toml").read_text())
    if not (
        task.name.startswith("metaworldplus-")
        and task.name.endswith("-privileged")
        and config["metadata"]["task_type"] == "trajectory"
        and config["verifier"]["environment_mode"] == "separate"
    ):
        raise ValueError("Only EFE MetaWorld+ privileged trajectory tasks are supported")
    shared = source / "embodied_first_exam/benchmarks/metaworldplus/privileged"
    assets = {
        "mw_tool": shared / "environment/mw_tool.py",
        "grade": shared / "tests/grade.py",
        "instance": task / "environment/instance.npz",
        "verifier_instance": task / "tests/instance.npz",
    }
    digest = hashlib.sha256(task_digest(task).encode())
    for name, path in sorted(assets.items()):
        if path.is_symlink():
            raise ValueError(f"Symlink asset: {path}")
        digest.update(name.encode() + b"\0" + path.read_bytes())
    if assets["instance"].read_bytes() != assets["verifier_instance"].read_bytes():
        raise ValueError("Agent and verifier frozen instances differ")
    return (task / "instruction.md").read_text(), digest.hexdigest(), assets


def make_row(task_dir, source_dir, template):
    instruction, digest, _ = inspect_task(task_dir, source_dir)
    return {
        "data_source": "efe_metaworldplus",
        "agent_name": "efe",
        "ability": "code_as_policy",
        "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": instruction}],
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": {
            "task_dir": str(Path(task_dir).resolve()),
            "task_sha256": digest,
            "template": template,
            "official_environment": False,
        },
    }
