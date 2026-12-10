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
"""Run one submission in a fresh resource-limited interpreter."""

import sys


def _run_child():
    import resource
    import runpy

    solution, memory_mb, output_mb, cpu_seconds, *environment = sys.argv[1:]
    if environment:
        import site

        # -S skips site initialization. Restore the isolated interpreter's package
        # paths and common contest builtins without rerunning training .pth hooks.
        sys.prefix, sys.exec_prefix, *sys.path = environment
        site.setquit()
        site.setcopyright()
        site.sethelper()
    for kind, value in (
        (resource.RLIMIT_AS, int(memory_mb) * 1024 * 1024),
        (resource.RLIMIT_FSIZE, int(output_mb) * 1024 * 1024),
        (resource.RLIMIT_CPU, int(cpu_seconds)),
        (resource.RLIMIT_CORE, 0),
    ):
        resource.setrlimit(kind, (value, value + 1 if kind == resource.RLIMIT_CPU else value))
    sys.argv = [solution]
    runpy.run_path(solution, run_name="__main__")


if __name__ == "__main__":
    _run_child()
