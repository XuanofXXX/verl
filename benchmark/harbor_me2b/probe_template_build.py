"""Check whether a template can be used as a build parent (not just started).

Requires E2B_API_KEY. Creates a derived template without modifying its parent.
This probe does not certify equivalence to any benchmark Docker image.
"""

import argparse
import json
import os
from pathlib import Path

from me2b import Template, default_build_logger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--alias", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"base": args.base, "alias": args.alias, "official_environment": False}
    builder = Template().from_template(args.base).set_user("root").run_cmd("cat /etc/os-release")
    try:
        result = Template.build(
            builder,
            alias=args.alias,
            api_key=os.environ["E2B_API_KEY"],
            on_build_logs=default_build_logger(),
        )
        report.update(status="success", template_id=result.template_id, build_id=result.build_id)
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
