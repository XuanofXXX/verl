# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Select the interpreter for CodeContests children independently of the training worker."""

import functools
import logging
import os
import subprocess
import sys

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

CHILD_ENV = {
    "PATH": os.defpath,
    "LANG": "C.UTF-8",
    "OMP_NUM_THREADS": "1",
    "VERL_SKIP_RUNTIME_CACHE_ISOLATION": "1",
}


@functools.lru_cache(maxsize=4)
def isolated_environment(executable):
    # Use the child's own isolated package paths, never the Ray worker's sys.path.
    if not os.path.isabs(executable):
        raise ValueError("CODECONTESTS_PYTHON must be an absolute path")
    probe = (
        "import resource, runpy, sys; print(sys.version.split()[0], sys.prefix, sys.exec_prefix, *sys.path, sep=chr(0))"
    )
    try:
        output = subprocess.check_output([executable, "-I", "-B", "-c", probe], env=CHILD_ENV, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Cannot start CodeContests interpreter {executable}") from exc
    version, *environment = output.decode().removesuffix("\n").split("\0")
    if version.split(".")[:2] != [str(v) for v in sys.version_info[:2]]:
        raise RuntimeError(f"CodeContests interpreter {executable} uses Python {version}, worker uses {sys.version}")
    logger.info("CodeContests interpreter %s (Python %s)", executable, version)
    return environment


def judge_python():
    executable = os.environ.get("CODECONTESTS_PYTHON")
    if not executable:
        return sys.executable
    # Fail as an infrastructure error before interpreting a child exit as a wrong answer.
    isolated_environment(executable)
    return executable
