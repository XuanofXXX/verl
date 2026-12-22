"""Import the pinned upstream CPU image into ME2B; run in .venv-harbor."""

import argparse
import json
import os
import time
from pathlib import Path

from me2b import Template

IMAGE = "ghcr.io/mll-lab-nu/efe@sha256:716487bc201923eac31a7359aed9b58c51e014a8fd4ae90533bc07dbf31b35cd"


def build(args):
    for key in ("NO_PROXY", "no_proxy"):
        os.environ[key] = os.environ.get(key, "") + ",localhost,127.0.0.1,.sankuai.com"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(image=IMAGE, alias=args.alias, status="building", started_at=time.time())
    try:
        with (args.output_dir / "build_image.log").open("w") as log:

            def on_log(item):
                log.write(str(item) + "\n")
                log.flush()

            result = Template.build(
                Template().from_image(IMAGE),
                alias=args.alias,
                api_key=args.api_key_file.read_text().strip(),
                cpu_count=2,
                memory_mb=5120,
                skip_cache=False,
                on_build_logs=on_log,
            )
        report.update(status="built", template=result.template_id, build_id=result.build_id)
    except Exception:
        report["status"] = "failed"
        raise
    finally:
        report["finished_at"] = time.time()
        (args.output_dir / "image_build.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alias", default="efe-metaworld-0-1-0")
    parser.add_argument(
        "--api-key-file", type=Path, default=Path(os.environ.get("E2B_API_KEY_FILE") or "../../.secrets/e2b_api_key")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output/efe"))
    build(parser.parse_args())
