"""Exercise orchestration locally with fake Ray, without SSH or GPUs."""

import importlib.util
import json
import os
import shlex
import shutil
import signal
import subprocess
import time
import uuid
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[2] / "scripts/hope/run_v1"
spec = importlib.util.spec_from_file_location("interactive_run", HERE / "run.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def test_ready_requires_both_fresh_workers(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    for rank in range(2):
        (state / f"worker-{rank}.status").write_text("phase=tunnel_running\n")
    assert launcher.allocation_ready(tmp_path)
    old = time.time() - 120
    os.utime(state / "worker-1.status", (old, old))
    assert not launcher.allocation_ready(tmp_path)


def test_ready_requires_current_relay_generation(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / ".secrets").mkdir()
    (tmp_path / ".secrets/relay.conf").write_text(f"10.0.0.2 {'b' * 32}\n")
    for rank in range(2):
        (tmp_path / f"state/worker-{rank}.status").write_text(f"phase=tunnel_running\nrelay_generation={'a' * 32}\n")
    assert not launcher.allocation_ready(tmp_path)
    for rank in range(2):
        (tmp_path / f"state/worker-{rank}.status").write_text(f"phase=tunnel_running\nrelay_generation={'b' * 32}\n")
    assert launcher.allocation_ready(tmp_path)


def test_worker_migrates_live_tunnel_without_restarting_sshd(tmp_path):
    """Run the actual worker shell with fake SSH processes and no network/GPU."""
    binaries = tmp_path / "bin"
    binaries.mkdir()
    secrets = tmp_path / ".secrets"
    secrets.mkdir()
    (tmp_path / "state").mkdir()
    for name in ["host-0", "login.pub"]:
        (secrets / name).write_text("test key\n")
    for generation in ["a" * 32, "b" * 32]:
        (secrets / f"relay_known_hosts.{generation}").write_text("test host key\n")
    (secrets / "relay.conf").write_text(f"10.0.0.1 {'a' * 32}\n")
    for name in ["ssh", "sshd"]:
        binary = binaries / name
        binary.write_text(
            '#!/bin/bash\nprintf "%s %s\\n" "$$" "$*" >> "$INTERACTIVE_DIR/' + name + '.events"\n'
            "trap 'exit 0' TERM\nwhile true; do /bin/sleep 0.05; done\n"
        )
        binary.chmod(0o700)
    (binaries / "sleep").write_text("#!/bin/bash\nexec /bin/sleep 0.05\n")
    (binaries / "sleep").chmod(0o700)
    env = dict(
        os.environ,
        PATH=f"{binaries}:{os.environ['PATH']}",
        INTERACTIVE_DIR=str(tmp_path),
        RELAY_HOST="10.0.0.1",
        RELAY_USER="test",
        PORT_BASE="24000",
        WORKERS="1",
        AFO_TASK_ID="0",
        TMPDIR=str(tmp_path),
    )

    def wait_for(predicate):
        deadline = time.monotonic() + 8
        while not predicate():
            assert process.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.02)

    status = tmp_path / "state/worker-0.status"
    process = subprocess.Popen(
        ["bash", str(HERE / "run_interactive_worker.sh")],
        env=env,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        wait_for(lambda: status.exists() and "phase=tunnel_running" in status.read_text())
        first_ssh = (tmp_path / "ssh.events").read_text().splitlines()[0]
        # Network failure reconnects using the current generation.
        os.kill(int(first_ssh.split()[0]), signal.SIGTERM)
        wait_for(lambda: len((tmp_path / "ssh.events").read_text().splitlines()) >= 2)
        # Invalid shared data is never sourced or allowed to kill sshd.
        (secrets / "relay.conf").write_text("$(touch bad) invalid\n")
        time.sleep(0.2)
        assert process.poll() is None
        next_config = secrets / "next.conf"
        next_config.write_text(f"10.0.0.2 {'b' * 32}\n")
        next_config.replace(secrets / "relay.conf")
        wait_for(lambda: "relay=10.0.0.2:24000" in status.read_text() and "phase=tunnel_running" in status.read_text())
        events = (tmp_path / "ssh.events").read_text()
        assert "test@10.0.0.1" in events and "test@10.0.0.2" in events
        assert f"relay_known_hosts.{'b' * 32}" in events
        assert "StrictHostKeyChecking=yes" in events
        assert len((tmp_path / "sshd.events").read_text().splitlines()) == 1
        assert "relay_protocol=1" in status.read_text()
    finally:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=5)
        finally:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


@pytest.mark.parametrize("interrupt", [False, True])
@pytest.mark.parametrize("workers", [1, 2, 3])
def test_workers_order_and_cleanup(tmp_path, interrupt, workers):
    state = tmp_path / "state"
    state.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    binaries = tmp_path / ".venv/bin"
    binaries.mkdir(parents=True)
    (binaries / "activate").write_text(f'export PATH="{binaries}:$PATH"\n')
    ray = binaries / "ray"
    ray.write_text('#!/bin/bash\necho "$AFO_TASK_ID $*" >> "$TEST_RAY_LOG"\n')
    ray.chmod(0o700)
    stamp = tmp_path / "output/stamp"
    stamp.mkdir(parents=True)
    (stamp / ".test.stamp").write_text("old")
    for rank in range(workers):
        (state / f"worker-{rank}.env").write_text(f"export AFO_TASK_ID={rank} AFO_APPID=test WORKERS={workers}\n")
    experiment = tmp_path / "experiment.sh"
    experiment.write_text("""#!/bin/bash
if [[ $AFO_TASK_ID == 0 ]]; then
    test ! -e output/stamp/.test.stamp || exit 5
    echo 'Ray head node started'
    for ((i=0; i<50; i++)); do
        ready=1
        for ((rank=1; rank<WORKERS; rank++)); do
            [[ -e worker-started-$rank ]] || ready=0
        done
        if [[ $ready == 1 ]]; then
            touch all-started
            [[ $TEST_INTERRUPT != 1 ]] || sleep 100
            exit 0
        fi
        sleep 0.1
    done
    exit 6
else
    touch worker-started-$AFO_TASK_ID
    tail -f /dev/null
fi
""")
    env = dict(os.environ, PATH=os.environ["PATH"], TEST_RAY_LOG=str(tmp_path / "ray.log"))
    env["TEST_INTERRUPT"] = "1" if interrupt else "0"
    processes = []
    try:
        for rank in [*range(1, workers), 0]:
            processes.append(
                subprocess.Popen(
                    [
                        "bash",
                        str(HERE / "remote_run.sh"),
                        str(tmp_path),
                        str(run),
                        str(rank),
                        str(tmp_path),
                        str(experiment),
                    ],
                    env=env,
                    start_new_session=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
        if interrupt:
            deadline = time.monotonic() + 15
            while not (tmp_path / "all-started").exists():
                assert time.monotonic() < deadline
                time.sleep(0.1)
            os.killpg(processes[-1].pid, signal.SIGINT)
        assert processes[-1].wait(timeout=20) == (130 if interrupt else 0)
        for process in processes[:-1]:
            process.wait(timeout=20)
        assert (tmp_path / "all-started").exists()
        for rank in range(workers):
            assert (run / f"stopped-{rank}").exists()
            assert (tmp_path / "ray.log").read_text().count(f"{rank} stop -f") == 2
    finally:
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def test_readiness_includes_all_three_workers(tmp_path):
    (tmp_path / "state").mkdir()
    (tmp_path / "run_v1.hope").write_text("[roles]\nworkers = 3\n")
    for rank in range(2):
        (tmp_path / f"state/worker-{rank}.status").write_text("phase=tunnel_running\n")
    assert not launcher.allocation_ready(tmp_path)
    (tmp_path / "state/worker-2.status").write_text("phase=tunnel_running\n")
    assert launcher.allocation_ready(tmp_path)


@pytest.mark.parametrize(
    "argv",
    [
        ["--allocation", "/job", "experiment.sh", "trainer.foo=1"],
        ["experiment.sh", "--allocation", "/job", "trainer.foo=1"],
        ["experiment.sh", "trainer.foo=1", "--allocation=/job"],
    ],
)
def test_allocation_option_position(argv):
    args = launcher.parse_args(argv)
    assert args.allocation == "/job"
    assert args.script == Path("experiment.sh")
    assert args.args == ["trainer.foo=1"]


def test_explicit_experiment_arguments():
    args = launcher.parse_args(["experiment.sh", "--allocation", "/job", "--", "--allocation", "experiment-value"])
    assert args.allocation == "/job"
    assert args.args == ["--allocation", "experiment-value"]


@pytest.mark.parametrize("workers", [1, 3])
def test_tmux_monitor_window_matches_workers_and_allows_rerun(tmp_path, monkeypatch, workers):
    """Use a private tmux server and fake training/nvitop; never SSH or use GPUs."""
    if not shutil.which("tmux"):
        pytest.skip("tmux is not installed")
    server = "verl-monitor-test-" + uuid.uuid4().hex
    original_run = subprocess.run

    def isolated_run(command, **kwargs):
        if command[0] == "tmux":
            command = ["tmux", "-L", server, "-f", "/dev/null", *command[1:]]
        return original_run(command, **kwargs)

    monkeypatch.setattr(launcher.subprocess, "run", isolated_run)
    monkeypatch.delenv("TMUX", raising=False)
    allocation = tmp_path / "allocation"
    (allocation / "state").mkdir(parents=True)
    (allocation / "run_v1.hope").write_text(f"[roles]\nworkers={workers}\n")
    for rank in range(workers):
        (allocation / f"state/worker-{rank}.env").write_text(f"export AFO_TASK_ID={rank}\n")
    binaries = tmp_path / ".venv/bin"
    binaries.mkdir(parents=True)
    (binaries / "activate").write_text(f"export VIRTUAL_ENV={shlex.quote(str(tmp_path / '.venv'))}\n")
    (binaries / "nvitop").write_text(
        '#!/bin/bash\nprintf "monitor-worker-%s venv=%s\\n" "$AFO_TASK_ID" "$VIRTUAL_ENV"\n'
        "while true; do sleep 1; done\n"
    )
    (binaries / "nvitop").chmod(0o700)
    script = tmp_path / "experiment.sh"
    script.touch()
    release = tmp_path / "release-training"

    def fake_ssh(allocation, rank, remote):
        if "remote_monitor.sh" in remote:
            return ["bash", "-c", remote]
        return [
            "bash",
            "-c",
            f"echo training-worker-{rank}; while [ ! -e {shlex.quote(str(release))} ]; do sleep 0.1; done",
        ]

    def fake_start(allocation, run, workers):
        for rank in range(workers):
            (run / f"worker-{rank}.log").write_text(f"training-worker-{rank}\n")

    monkeypatch.setattr(launcher, "start_workers", fake_start)

    monkeypatch.setattr(launcher, "ROOT", tmp_path)
    monkeypatch.setattr(launcher, "ssh_command", fake_ssh)
    monkeypatch.setattr(launcher, "select_allocation", lambda _: allocation)
    monkeypatch.setattr(launcher, "parse_args", lambda: Namespace(script=script, allocation=str(allocation), args=[]))
    session = "afo-allocation"

    def wait_for(predicate):
        deadline = time.monotonic() + 10
        while not predicate():
            assert time.monotonic() < deadline
            time.sleep(0.05)

    try:
        launcher.tmux("new-session", "-d", "-s", "seed", "sleep 120")
        launcher.tmux("set-option", "-g", "base-index", "1")
        launcher.tmux("set-option", "-g", "pane-base-index", "1")
        launcher.main()
        assert launcher.tmux("list-windows", "-t", session, "-F", "#{window_index}:#{window_name}").splitlines() == [
            "0:experiment",
            "1:nvitop",
        ]
        assert launcher.tmux("display-message", "-p", "-t", session, "#{window_index}") == "0"
        geometry = "#{pane_index}:#{pane_left}:#{pane_top}:#{pane_width}:#{pane_height}"
        assert launcher.tmux("list-panes", "-t", f"{session}:0", "-F", geometry) == launcher.tmux(
            "list-panes", "-t", f"{session}:1", "-F", geometry
        )
        for rank in range(workers):
            for index, prefix in [(0, "training"), (1, "monitor")]:
                target = f"{session}:{index}.{rank}"
                expected = f"{prefix}-worker-{rank}"
                wait_for(
                    lambda expected=expected, target=target: (
                        expected in launcher.tmux("capture-pane", "-p", "-t", target)
                    )
                )
        with pytest.raises(ValueError, match="still active"):
            launcher.main()
        # Losing/recreating the viewing session must neither launch another run
        # nor authorize one while workers have not confirmed completion.
        run = launcher.current_run(allocation)
        launcher.tmux("kill-session", "-t", session)
        with pytest.raises(ValueError, match="still active"):
            launcher.main()
        launcher.show_windows(allocation, run, workers, script.stem)
        assert len(list((allocation / "runs").iterdir())) == 1
        release.touch()
        for rank in range(workers):
            (run / f"exit-{rank}.json").write_text(json.dumps({"exit_code": 0}))
        wait_for(lambda: not launcher.previous_terminals_active(session))
        assert "0" in launcher.tmux("list-panes", "-t", f"{session}:1", "-F", "#{pane_dead}")
        launcher.show_windows(allocation, run, workers, script.stem)
        wait_for(lambda: not launcher.previous_terminals_active(session))
        launcher.main()  # Live monitoring must not prevent replacing a completed run.
        assert len(list((allocation / "runs").iterdir())) == 2
        assert launcher.tmux("list-windows", "-t", session, "-F", "#{window_index}").splitlines() == ["0", "1"]
    finally:
        isolated_run(["tmux", "kill-server"], capture_output=True)
