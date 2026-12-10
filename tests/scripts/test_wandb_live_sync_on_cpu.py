# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("error_source", ["stderr", "core"])
def test_live_sync_restarts_stalled_cli_for_same_record(tmp_path, error_source):
    # Exercise actual process termination and CLI arguments without uploading.
    run_dir = tmp_path / "wandb/offline-run-test-id123"
    run_dir.mkdir(parents=True)
    record = run_dir / "run-id123.wandb"
    record.write_bytes(b"fixture record")
    (tmp_path / "wandb.py").write_text(
        """import os, sys, time
from pathlib import Path
record = Path(sys.argv[-1])
assert sys.argv[1:-1] == ["beta", "sync", "--live", "--no-skip-online", "--no-skip-synced", "--yes"]
assert os.environ["WANDB_MODE"] == "online"
assert os.environ["https_proxy"] == "http://same-proxy.invalid"
with (record.parent / "calls").open("a") as calls:
    calls.write(f"{os.getpid()} {record}\\n")
if "attempt-1-" in os.environ["WANDB_DIR"]:
    if os.environ["ERROR_SOURCE"] == "stderr":
        print("wandb: 403 encountered", file=sys.stderr, flush=True)
    else:
        logs = Path(os.environ["WANDB_DIR"]) / "wandb/logs"
        logs.mkdir(parents=True)
        (logs / "debug-sync.test.log").write_text('{"msg":"filestream: fatal error: 403 Forbidden"}\\n')
    time.sleep(60)
record.with_suffix(".wandb.synced").touch()
"""
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; from scripts.hope.wandb_live_sync import supervise; "
            "supervise(Path('wandb/offline-run-test-id123'), poll_interval=0.02, retry_delay=0, max_attempts=2)",
        ],
        cwd=tmp_path,
        env=dict(
            os.environ,
            PYTHONPATH=str(ROOT),
            WANDB_MODE="offline",
            ERROR_SOURCE=error_source,
            https_proxy="http://same-proxy.invalid",
        ),
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    calls = (run_dir / "calls").read_text().splitlines()
    assert len(calls) == 2
    first_pid, first_record = calls[0].split(" ", 1)
    second_pid, second_record = calls[1].split(" ", 1)
    assert first_pid != second_pid
    assert first_record == second_record == str(record)
    assert "W&B synced run-id123.wandb" in result.stdout


@pytest.mark.parametrize("rank,enabled,starts", [("0", "1", True), ("1", "1", False), ("0", "0", False)])
def test_template_follows_only_this_training_command(tmp_path, rank, enabled, starts):
    source = (ROOT / "scripts/hope/qwen3_30a3b_template.sh").read_text()
    start = source.index("with_wandb_sync() (")
    wrapper = source[start : source.index("\n)\n", start) + 2]
    assert "with_wandb_sync ray job submit" in source
    assert 'with_wandb_sync stdbuf -oL -eL "${TRAIN_ARGS[@]}"' in source
    # Create the transaction file after startup, as the real trainer does.
    writer = tmp_path / "train.sh"
    writer.write_text(
        'dir="$LOG_DIR/wandb/offline-run-test-abc"\n'
        'mkdir -p "$dir"\nprintf "fixture record" > "$dir/run-abc.wandb"\n'
        "if [[ $node_rank == 0 && $wandb_live_sync == 1 ]]; then\n"
        '  for i in {1..60}; do [[ -e "$dir/run-abc.wandb.synced" ]] && break; sleep 0.1; done\n'
        "fi\nexit 17\n"
    )
    (tmp_path / "wandb.py").write_text(
        "from pathlib import Path\nimport sys\nPath(sys.argv[-1]).with_suffix('.wandb.synced').touch()\n"
    )
    result = subprocess.run(
        ["bash", "-ec", wrapper + '\nwith_wandb_sync bash "$LOG_DIR/train.sh"'],
        cwd=tmp_path,
        env=dict(
            os.environ,
            PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",
            PYTHONPATH=str(ROOT),
            LOG_DIR=str(tmp_path),
            node_rank=rank,
            wandb_live_sync=enabled,
        ),
        timeout=12,
    )
    assert result.returncode == 17
    assert (tmp_path / "wandb/offline-run-test-abc/run-abc.wandb.synced").exists() == starts
    assert (tmp_path / "wandb_sync.log").exists() == starts


def test_template_mirrors_same_live_record_with_independent_credentials_and_state(tmp_path):
    source = (ROOT / "scripts/hope/qwen3_30a3b_template.sh").read_text()
    start = source.index("with_wandb_sync() (")
    wrapper = source[start : source.index("\n)\n", start) + 2]
    config = tmp_path / "wandb_local/mirror.json"
    config.parent.mkdir()
    config.write_text('{"url":"http://10.0.0.8:9090","entity":"local-team","api_key":"local-key"}')
    config.chmod(0o600)
    repo = tmp_path / "code/verl"
    repo.mkdir(parents=True)
    run = tmp_path / "wandb/offline-run-example"
    (run / "files").mkdir(parents=True)
    (run / "files/example").write_text("media")
    record = run / "run-abc.wandb"
    record.write_bytes(b"fixture record")
    (tmp_path / "wandb.py").write_text(
        """import os, sys
from pathlib import Path
env = os.environ
source = Path(sys.argv[-1])
root = Path(env["LOG_DIR"])
assert source.samefile(root / "wandb/offline-run-example/run-abc.wandb")
assert (source.parent / "files/example").read_text() == "media"
if env["WANDB_BASE_URL"] == "http://10.0.0.8:9090":
    assert env["WANDB_API_KEY"] == "local-key"
    assert env["WANDB_ENTITY"] == "local-team"
    assert sys.argv[-3:-1] == ["--entity", "local-team"]
    assert {"localhost", "cluster", "10.0.0.8"} <= set(env["NO_PROXY"].split(","))
    assert env["no_proxy"] == env["NO_PROXY"]
    assert source.is_symlink()
    name = "mirror"
else:
    assert env["WANDB_BASE_URL"] == "https://api.wandb.ai"
    assert env["WANDB_API_KEY"] == "cloud-key"
    assert env["NO_PROXY"] == "cluster"
    assert not source.is_symlink()
    name = "cloud"
source.with_suffix(".wandb.synced").touch()
(root / name).touch()
"""
    )
    result = subprocess.run(
        [
            "bash",
            "-euc",
            wrapper
            + """\nwith_wandb_sync bash -c '
for i in {1..100}; do
    if [[ -f cloud && -f mirror ]]; then exit 17; fi
    sleep .05
done
exit 1'""",
        ],
        cwd=tmp_path,
        env=dict(
            os.environ,
            PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}",
            PYTHONPATH=str(ROOT),
            LOG_DIR=str(tmp_path),
            VERL_DIR=str(repo),
            WANDB_BASE_URL="https://api.wandb.ai",
            WANDB_API_KEY="cloud-key",
            NO_PROXY="cluster",
            no_proxy="localhost",
            node_rank="0",
            wandb_live_sync="1",
        ),
        timeout=15,
    )
    assert result.returncode == 17
    assert len(list(run.rglob("*.wandb.synced"))) == 2
    for log in ("wandb_sync.log", "wandb_mirror.log"):
        text = (tmp_path / log).read_text()
        assert "W&B synced run-abc.wandb" in text
        assert "local-key" not in text
