"""Exercise real supervisor/client processes with CPU stand-ins, never CUDA."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[2] / "scripts/hope/run_v1"


def wait_for(predicate, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "Timed out waiting for supervisor transition"
        time.sleep(0.05)


@pytest.fixture
def supervisor(tmp_path):
    # Short AF_UNIX pathname (pytest's full tmp_path can exceed the kernel limit).
    import tempfile

    with tempfile.TemporaryDirectory(prefix="idle-test-") as runtime:
        sock = Path(runtime) / "idle.sock"
        state = tmp_path / "idle.json"
        external = tmp_path / "external.json"
        external.write_text("[]")
        load = tmp_path / "load.py"
        load.write_text("import time\nwhile True: time.sleep(0.1)\n")
        runner = tmp_path / "serve.py"
        runner.write_text(
            "import sys, json\nfrom pathlib import Path\n"
            f"sys.path.insert(0, {str(HERE)!r})\nfrom gpu_idle import serve\n"
            f"serve({str(sock)!r}, {str(state)!r}, 80, devices=2, "
            f"command=[sys.executable, {str(load)!r}], "
            f"query=lambda: set(json.loads(Path({str(external)!r}).read_text())))\n"
        )
        process = subprocess.Popen([sys.executable, str(runner)], start_new_session=True)
        try:
            wait_for(lambda: state.exists() and json.loads(state.read_text())["phase"] == "idle_load")
            yield sock, state, external
        finally:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            finally:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.mark.parametrize("outcome", ["normal", "failure", "term", "kill_wrapper"])
def test_experiment_handoff_and_recovery(supervisor, tmp_path, outcome):
    sock, state, external = supervisor
    before = json.loads(state.read_text())["load_pids"]
    assert len(before) == 2
    started = tmp_path / "started"
    finish = tmp_path / "finish"
    experiment = tmp_path / "experiment.py"
    experiment.write_text(
        "import json, os, time\nfrom pathlib import Path\n"
        f"assert not json.loads(Path({str(state)!r}).read_text())['load_pids']\n"
        f"Path({str(started)!r}).write_text(str(os.getpid()))\n"
        f"while not Path({str(finish)!r}).exists(): time.sleep(0.05)\n"
        f"raise SystemExit({7 if outcome == 'failure' else 0})\n"
    )
    command = [sys.executable, str(HERE / "gpu_idle.py"), "run", "--socket", str(sock), "--"]
    client = subprocess.Popen([*command, sys.executable, str(experiment)])
    experiment_pid = None
    try:
        wait_for(started.exists)
        experiment_pid = int(started.read_text())
        for pid in before.values():
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        # Another experiment must not run on this worker while the first holds it.
        conflict = subprocess.run([*command, sys.executable, "-c", "raise SystemExit(42)"], capture_output=True)
        assert conflict.returncode == 1
        assert b"already holds" in conflict.stderr
        if outcome == "kill_wrapper":
            client.kill()
            assert client.wait(timeout=5) == -signal.SIGKILL
            time.sleep(1.2)
            assert json.loads(state.read_text())["phase"] == "experiment"
        # Simulate a remaining training GPU process; it must suppress load restart.
        external.write_text("[987654321]")
        if outcome == "term":
            client.terminate()
        else:
            finish.touch()
        if outcome != "kill_wrapper":
            assert client.wait(timeout=8) == {"normal": 0, "failure": 7, "term": 143}[outcome]
        wait_for(lambda: json.loads(state.read_text())["phase"] == "external_gpu_processes")
        assert not json.loads(state.read_text())["load_pids"]
        external.write_text("[]")
        wait_for(lambda: json.loads(state.read_text())["phase"] == "idle_load")
        assert len(json.loads(state.read_text())["load_pids"]) == 2
    finally:
        if client.poll() is None:
            client.kill()
            client.wait()
        if experiment_pid is not None:
            try:
                os.killpg(experiment_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def test_failed_gpu_query_stops_loads(supervisor):
    sock, state, external = supervisor
    external.write_text("invalid query output")
    wait_for(lambda: json.loads(state.read_text())["phase"] == "gpu_query_failed")
    assert not json.loads(state.read_text())["load_pids"]
    external.write_text("[]")
    wait_for(lambda: json.loads(state.read_text())["phase"] == "idle_load")


@pytest.mark.parametrize("exit_code", [0, 7])
@pytest.mark.parametrize("mode", ["direct", "detached", "detached_stop"])
def test_remote_run_holds_lease_through_ray_cleanup(supervisor, tmp_path, exit_code, mode):
    sock, idle_state, external = supervisor
    state = tmp_path / "state"
    state.mkdir()
    run = tmp_path / "run"
    run.mkdir()
    binaries = tmp_path / ".venv/bin"
    binaries.mkdir(parents=True)
    (binaries / "activate").write_text(f'export PATH="{binaries}:$PATH"\n')
    (tmp_path / "gpu_idle.py").write_text((HERE / "gpu_idle.py").read_text())
    (state / "worker-0.env").write_text(
        f"export AFO_TASK_ID=0 AFO_APPID=test WORKERS=1\n"
        f"export RUN_V1_IDLE_SOCKET={sock} RUN_V1_IDLE_PYTHON={sys.executable}\n"
    )
    ray = binaries / "ray"
    ray.write_text(
        f"#!{sys.executable}\nimport json\nfrom pathlib import Path\n"
        f"assert not json.loads(Path({str(idle_state)!r}).read_text())['load_pids']\n"
        f"with Path({str(tmp_path / 'ray.log')!r}).open('a') as log: log.write('clean\\n')\n"
    )
    ray.chmod(0o700)
    experiment = tmp_path / "experiment.sh"
    experiment.write_text(
        f"touch {tmp_path / 'started'}\nwhile true; do sleep 0.1; done\n"
        if mode == "detached_stop"
        else f"exit {exit_code}\n"
    )
    if mode == "direct":
        result = subprocess.run(
            ["bash", str(HERE / "remote_run.sh"), str(tmp_path), str(run), "0", str(tmp_path), str(experiment)],
            capture_output=True,
            timeout=15,
        )
        assert result.returncode == exit_code, result.stderr.decode()
    else:
        (run / "job.json").write_text(
            json.dumps(
                {
                    "allocation": str(tmp_path),
                    "repo": str(tmp_path),
                    "script": str(experiment),
                    "args": [],
                    "workers": 1,
                    "remote_run": str(HERE / "remote_run.sh"),
                }
            )
        )
        try:
            subprocess.run(
                [sys.executable, str(HERE / "remote_job.py"), "start", str(run), "0"], check=True, timeout=20
            )
            (run / "launch").touch()
            if mode == "detached_stop":
                wait_for((tmp_path / "started").exists)
                assert json.loads(idle_state.read_text())["phase"] == "experiment"
                (run / "stop").touch()
            wait_for((run / "exit-0.json").exists)
            assert json.loads((run / "exit-0.json").read_text())["exit_code"] == (
                143 if mode == "detached_stop" else exit_code
            )
        finally:
            (run / "stop").touch()
            wait_for((run / "exit-0.json").exists)
    assert (run / "stopped-0").exists()
    assert (tmp_path / "ray.log").read_text() == "clean\nclean\n"
    wait_for(lambda: json.loads(idle_state.read_text())["phase"] == "idle_load")
