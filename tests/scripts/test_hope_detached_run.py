"""Real detached subprocesses and shared control files, with fake Ray and no GPUs."""

import importlib.util
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[2] / "scripts/hope/run_v1"
spec = importlib.util.spec_from_file_location("detached_launcher", HERE / "run.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def wait_for(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Timed out waiting for worker state"
        time.sleep(0.05)


def prepare(tmp_path, workers, outcome=None):
    run = tmp_path / "runs/test"
    run.mkdir(parents=True)
    (tmp_path / "state").mkdir()
    binaries = tmp_path / ".venv/bin"
    binaries.mkdir(parents=True)
    (binaries / "activate").write_text(f'export PATH="{binaries}:$PATH"\n')
    ray = binaries / "ray"
    ray.write_text(f'#!/bin/bash\necho "$AFO_TASK_ID $*" >> {shlex.quote(str(tmp_path / "ray.log"))}\n')
    ray.chmod(0o700)
    for rank in range(workers):
        (tmp_path / f"state/worker-{rank}.env").write_text(
            f"export AFO_TASK_ID={rank} AFO_APPID=test WORKERS={workers}\n"
        )
    script = tmp_path / "experiment.sh"
    script.write_text(
        'echo "worker-$AFO_TASK_ID started"\ntouch "started-$AFO_TASK_ID"\n'
        'if [[ $AFO_TASK_ID == 0 ]]; then echo "Ray head node started"; fi\n'
        + (f"exit {outcome}\n" if outcome is not None else "while true; do sleep 0.1; done\n")
    )
    (run / "job.json").write_text(
        json.dumps(
            {
                "allocation": str(tmp_path),
                "repo": str(tmp_path),
                "script": str(script),
                "args": [],
                "workers": workers,
                "remote_run": str(HERE / "remote_run.sh"),
            }
        )
    )
    (tmp_path / "state/current_run.json").write_text(json.dumps({"run": str(run)}))
    return run


def start(run, rank):
    subprocess.run([sys.executable, str(HERE / "remote_job.py"), "start", str(run), str(rank)], check=True, timeout=20)


@pytest.mark.parametrize("workers", [1, 3])
def test_hangup_and_viewer_exit_preserve_job_until_explicit_stop(tmp_path, workers):
    run = prepare(tmp_path, workers)
    # Simulate an SSH command session. Its children receive SIGHUP on disconnect.
    command = shlex.join([sys.executable, str(HERE / "remote_job.py"), "start", str(run), "0"])
    connection = subprocess.Popen(["bash", "-c", command + "; sleep 1000"], start_new_session=True)
    viewer = None
    try:
        wait_for(lambda: (run / "worker-0.json").exists())
        for rank in range(1, workers):
            start(run, rank)
        assert not (tmp_path / "ray.log").exists()  # No work before all nodes are committed.
        (run / "launch").touch()
        wait_for(lambda: all((tmp_path / f"started-{rank}").exists() for rank in range(workers)))
        os.killpg(connection.pid, signal.SIGHUP)
        connection.wait(timeout=5)
        viewer = subprocess.Popen(
            [sys.executable, str(HERE / "remote_job.py"), "follow", str(run), "0"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        os.killpg(viewer.pid, signal.SIGINT)
        viewer.wait(timeout=5)
        start(run, 0)  # Retry after a lost SSH acknowledgement must not launch twice.
        time.sleep(0.5)
        assert not any(run.glob("exit-*.json"))
        assert len((tmp_path / "ray.log").read_text().splitlines()) == workers
        for rank in range(workers):
            state = json.loads((run / f"worker-{rank}.json").read_text())
            os.kill(state["child_pid"], 0)
        (run / "stop").touch()
        wait_for(lambda: launcher.run_finished(run, workers))
        for rank in range(workers):
            assert (tmp_path / "ray.log").read_text().count(f"{rank} stop -f") == 2
            assert json.loads((run / f"exit-{rank}.json").read_text())["exit_code"] == 143
    finally:
        (run / "stop").touch()
        if connection.poll() is None:
            os.killpg(connection.pid, signal.SIGKILL)
            connection.wait()
        if viewer and viewer.poll() is None:
            viewer.kill()
            viewer.wait()
        wait_for(lambda: launcher.run_finished(run, workers))


@pytest.mark.parametrize("outcome", [0, 7, "cancel"])
def test_exit_status_and_cancel_before_launch(tmp_path, outcome):
    run = prepare(tmp_path, 1, outcome if isinstance(outcome, int) else None)
    start(run, 0)
    (run / ("stop" if outcome == "cancel" else "launch")).touch()
    wait_for(lambda: launcher.run_finished(run, 1))
    assert json.loads((run / "exit-0.json").read_text())["exit_code"] == (125 if outcome == "cancel" else outcome)
    assert (tmp_path / "ray.log").exists() == (outcome != "cancel")


def test_missing_tmux_and_stale_heartbeat_do_not_allow_duplicate_run(tmp_path, monkeypatch):
    run = prepare(tmp_path, 1)
    (run / "worker-0.json").write_text('{"phase":"running","updated_at":0}')
    monkeypatch.setattr(launcher, "select_allocation", lambda _: tmp_path)
    monkeypatch.setattr(launcher, "allocation_workers", lambda _: 1)
    monkeypatch.setattr(launcher, "parse_args", lambda: launcher_args)
    # No network or tmux calls may be needed to reject an unresolved previous run.
    launcher_args = Namespace(script=tmp_path / "experiment.sh", allocation=str(tmp_path), args=[])
    with pytest.raises(ValueError, match="still active or unconfirmed"):
        launcher.main()
    assert len(list((tmp_path / "runs").iterdir())) == 1


def test_stop_and_status_work_without_relay(tmp_path, monkeypatch, capsys):
    run = prepare(tmp_path, 1)
    parse = launcher.parse_args
    for action in ["--stop", "--status"]:
        args = parse(["--allocation", str(tmp_path), action])
        monkeypatch.setattr(launcher, "parse_args", lambda args=args: args)
        launcher.main()
        if action == "--stop":
            assert (run / "stop").exists()
        else:
            assert "unconfirmed" in capsys.readouterr().out
