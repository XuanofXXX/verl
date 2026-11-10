"""Make a diagnostic task copy; never use its score as a Terminal-Bench result."""

import argparse
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / "terminal-bench-2" / "regex-log"
    # copytree refuses to overwrite an existing task or previous test run.
    shutil.copytree(source, args.destination)
    (args.destination / "task.toml").write_text("""schema_version = "1.1"
[metadata]
name = "me2b-regex-log-smoke-not-benchmark"
[agent]
timeout_sec = 60
[verifier]
timeout_sec = 60
[environment]
workdir = "/app"
cpus = 1
memory_mb = 512
storage_mb = 1024
""")
    (args.destination / "tests" / "test.sh").write_text("""#!/bin/bash
# Diagnostic only: original test function, default template's Python, no pytest.
mkdir -p /logs/verifier
python3 - <<'PY'
import runpy
from pathlib import Path
try:
    runpy.run_path('/tests/test_outputs.py')['test_regex_matches_dates']()
except BaseException:
    Path('/logs/verifier/reward.txt').write_text('0\\n')
    raise
else:
    Path('/logs/verifier/reward.txt').write_text('1\\n')
    print('Original regex-log test function passed (diagnostic only)')
PY
""")
    print(args.destination)


if __name__ == "__main__":
    main()
