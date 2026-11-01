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
"""Checks for native default audit command parsing and stage reporting."""

from pathlib import Path

import pytest

from examples.bytedance_codecontests import audit_default as audit


def test_generator_command_comments_and_quoted_arguments():
    assert audit.commands('# heading\n./gen -label "two words" # note') == [
        (2, './gen -label "two words" # note', ["-label", "two words"])
    ]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "# only comment",
        "bash gen.sh",
        "./gen > output",
        "./gen && touch x",
        "./gen -n $N",
        "./gen -n $((1 + 2))",
        "./gen -n `echo 2`",
    ],
)
def test_no_shell_command_execution(text):
    with pytest.raises(ValueError):
        audit.commands(text)


def test_stops_at_validator_failure_without_running_reference(monkeypatch):
    row = dict(
        source="unit",
        id="1",
        title="test",
        validator="v",
        checker="c",
        generator="g",
        generator_cmd="./gen -n 1\n./gen -n 2",
        time_limit=1000,
        memory_limit=256,
        references=[(0, {"code": "reference"})],
    )
    calls = []
    monkeypatch.setattr(audit, "compile_checker", lambda code: Path("/tmp") / code)

    def execute(binary, args, directory, **kwargs):
        calls.append(binary.name)
        (directory / kwargs["output"]).write_text("invalid input\n")
        return 0, ""

    monkeypatch.setattr(audit, "execute", execute)
    monkeypatch.setattr(audit, "run_judge", lambda *a, **kw: (3, "invalid input"))
    report = audit.audit(row)
    assert report["status"] == "failed"
    assert report["stage"] == "validator"
    assert report["cases_passed"] == 0
    assert report["command_line"] == 1
    assert report["commands_total"] == 2
    assert calls == ["g"]


def test_execute_resource_limit_and_output(tmp_path):
    status, _ = audit.execute(Path("/usr/bin/yes"), [], tmp_path, output="output", output_mb=1)
    assert status != 0
    assert (tmp_path / "output").stat().st_size <= 1024**2
