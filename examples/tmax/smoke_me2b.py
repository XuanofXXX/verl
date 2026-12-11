"""Check the real training-to-Harbor bridge on a prepared Python-capable template.

This is an integration smoke with an explicitly adapted toy task, not TMax qualification.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

from examples.tmax.remote_sandbox import RemoteHarborSandbox
from examples.tmax.tasks import inspect_task


async def smoke(args):
    repo = Path(__file__).resolve().parents[2]
    task = repo / "examples/tmax/smoke_task"
    _, digest = inspect_task(task)
    output = repo / "output/tmax_me2b/smoke" / uuid4().hex
    output.mkdir(parents=True)
    mapping = output / "templates.json"
    mapping.write_text(
        json.dumps(
            {
                task.name: {
                    "template": args.template,
                    "docker_image": None,
                    "task_sha256": digest,
                    "official_environment": False,
                }
            }
        )
    )
    results = {}
    for mode in ("no_op", "oracle"):
        env = RemoteHarborSandbox(
            str(task),
            digest,
            python=str(repo / ".venv-harbor/bin/python"),
            repo_dir=str(repo),
            api_key_file=str(args.api_key_file.resolve()),
            log_dir=str(output / "trials"),
            template_map=str(mapping),
            allow_adapted_environment=True,
            setup_timeout=120,
        )
        try:
            await env.start()
            # Use a fresh instance per rollout. Fake agent reward must be discarded by verify().
            await env.execute("mkdir -p /app /logs/verifier; rm -f /app/answer.txt; echo 1 > /logs/verifier/reward.txt")
            if mode == "oracle":
                await env.execute("printf '42\\n' > /app/answer.txt")
            results[mode] = await env.verify()
        finally:
            await env.close()
    (output / "result.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({**results, "output": str(output)}, indent=2))
    if results != {"no_op": 0.0, "oracle": 1.0}:
        raise RuntimeError("ME2B bridge smoke failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True)
    parser.add_argument(
        "--api-key-file", type=Path, default=Path(os.environ.get("E2B_API_KEY_FILE") or "../../.secrets/e2b_api_key")
    )
    asyncio.run(smoke(parser.parse_args()))
