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
"""Install a pinned official testlib header; never downloads during training."""

import os
import urllib.request
from pathlib import Path

from examples.bytedance_codecontests.checker import DEFAULT_TESTLIB, TESTLIB_COMMIT


def main():
    target = Path(os.environ.get("CODECONTESTS_TESTLIB", DEFAULT_TESTLIB))
    target.parent.mkdir(parents=True, exist_ok=True)
    for name, destination in (("testlib.h", target), ("LICENSE", target.with_name("testlib.LICENSE"))):
        url = f"https://raw.githubusercontent.com/MikeMirzayanov/testlib/{TESTLIB_COMMIT}/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(destination)
    print(f"Installed testlib {TESTLIB_COMMIT} to {target}")


if __name__ == "__main__":
    main()
