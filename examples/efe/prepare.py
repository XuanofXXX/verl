"""Prepare one pinned smoke row and the Hydra agent-loop config (no train/val split)."""

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from omegaconf import OmegaConf

from examples.efe.tasks import make_row


def prepare(args):
    repo = Path(__file__).resolve().parents[2]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    build = json.loads(args.image_build.read_text())
    if build["status"] != "built":
        raise ValueError("Image template build did not succeed")
    template = build["template"]
    row = make_row(args.task_dir, args.source_dir, template)
    pd.DataFrame([row]).to_parquet(output / "smoke.parquet", index=False)
    sandbox = dict(
        python=str(repo / ".venv-harbor/bin/python"),
        repo_dir=str(repo),
        api_key_file=str(args.api_key_file.resolve()),
        source_dir=str(args.source_dir.resolve()),
        template=template,
        log_dir=str(output / "trials"),
        setup_timeout=180,
        command_timeout=180,
        episode_timeout=1800,
        verifier_timeout=600,
        cleanup_timeout=120,
    )
    OmegaConf.save(
        OmegaConf.create(
            [
                dict(
                    name="efe",
                    _target_="examples.efe.agent_loop.EFEAgentLoop",
                    max_turns=16,
                    max_concurrent=2,
                    sandbox=sandbox,
                )
            ]
        ),
        output / "agent_loop.yaml",
    )
    manifest = dict(row=row, sandbox=sandbox, image_build=build, official_environment=False)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/efe/source"))
    parser.add_argument(
        "--task-dir", type=Path, default=Path("data/efe/source/tasks/metaworldplus/metaworldplus-reach-i00-privileged")
    )
    parser.add_argument("--image-build", type=Path, default=Path("output/efe/image_build.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/efe/prepared"))
    parser.add_argument(
        "--api-key-file", type=Path, default=Path(os.environ.get("E2B_API_KEY_FILE") or "../../.secrets/e2b_api_key")
    )
    prepare(parser.parse_args())
