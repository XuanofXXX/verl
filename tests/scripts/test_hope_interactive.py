"""CPU-only checks; never contact Hope or change the real SSH account."""

import errno
import importlib.util
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock

import pytest

HERE = Path(__file__).resolve().parents[2] / "scripts" / "hope" / "run_v1"
spec = importlib.util.spec_from_file_location("hope_interactive", HERE / "prepare.py")
interactive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(interactive)


@pytest.mark.parametrize(
    "flags",
    [
        ["train.sh"],
        ["-n", "0"],
        ["-n", "bad"],
        ["-n", "2", "--port-base", "65535"],
        ["--port-base", "22"],
        ["train.sh", "--relay-host", "10.0.0.1"],
        ["--idle-gpu-util", "-1"],
        ["--idle-gpu-util", "101"],
    ],
)
def test_invalid_cli(flags):
    with pytest.raises(SystemExit):
        interactive.parse_args(flags)


@pytest.fixture
def prepared_environment(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setattr(interactive.subprocess, "check_output", lambda *a, **k: "10.0.0.1\n")
    monkeypatch.setattr(interactive.socket, "socket", MagicMock())
    monkeypatch.setattr(interactive.socket, "create_connection", MagicMock())
    process = MagicMock()
    process.poll.return_value = None
    original_popen = subprocess.Popen
    monkeypatch.setattr(
        interactive.subprocess, "Popen", lambda cmd, **kw: process if cmd[0] == "ssh" else original_popen(cmd, **kw)
    )
    original_run = subprocess.run

    def fake_keygen(cmd, **kwargs):
        assert cmd[0] == "ssh-keygen"
        path = Path(cmd[-1])
        path.write_text("fake private key")
        path.with_suffix(".pub").write_text("ssh-ed25519 fake-key test\n")

    monkeypatch.setattr(interactive.subprocess, "run", fake_keygen)
    # Supply public host keys even on test machines without an SSH server.
    host_key = tmp_path / "host.pub"
    host_key.write_text("ssh-ed25519 fake-host-key\n")
    original_glob = Path.glob
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pattern: iter([host_key]) if str(self) == "/etc/ssh" else original_glob(self, pattern),
    )
    return tmp_path, home, process, original_run


def test_prepare_and_generated_shell(prepared_environment):
    root, home, process, run = prepared_environment
    worker = interactive.prepare(interactive.parse_args(["-n", "2"]), root)
    assert worker.is_file()
    assert worker.parent.stat().st_mode & 0o777 == 0o700
    auth = (home / ".ssh" / "authorized_keys").read_text()
    assert 'permitlisten="127.0.0.1:24000"' in auth
    assert 'permitlisten="127.0.0.1:24001"' in auth
    assert 'command="/bin/false"' in auth
    assert ".secrets/" in (worker.parent / ".hopeignore").read_text()
    assert "export IDLE_GPU_UTIL=100\n" in worker.read_text()
    assert (worker.parent / "gpu_idle.py").is_file()
    for script in [worker, worker.parent / "connect.sh", worker.parent / "experiment.sh"]:
        assert run(["bash", "-n", str(script)]).returncode == 0
    assert run(["bash", str(worker.parent / "connect.sh"), "2"]).returncode == 2
    process.terminate.assert_called_once()
    # Existing template continues to determine GPU resources and image.
    hope = interactive.render_hope(worker, interactive.parse_args(["-n", "2"]))
    assert "workers = 2" in hope.read_text()
    assert "worker.script = bash run_interactive_worker.sh" in hope.read_text()
    assert "afo.app.env.YARN_CONTAINER_RUNTIME_DOCKER_SHM_SIZE_BYTES = 120000000000" in hope.read_text()
    assert "afo.app.env.VERL_OUTPUT_DIR = " in hope.read_text()
    assert "afo.app.env.yarn_container_runtime" not in hope.read_text()


def test_idle_load_can_be_disabled(prepared_environment):
    root, home, process, run = prepared_environment
    worker = interactive.prepare(interactive.parse_args(["--idle-gpu-util", "0"]), root)
    assert "export IDLE_GPU_UTIL=0\n" in worker.read_text()


def test_failed_preflight(prepared_environment):
    root, home, process, run = prepared_environment
    process.poll.return_value = 255
    with pytest.raises(RuntimeError, match="authentication/forwarding failed"):
        interactive.prepare(interactive.parse_args([]), root)
    process.terminate.assert_called_once()
    assert not list((root / "output/interactive").glob("*/.secrets/relay.conf"))


def test_failed_preparation_never_submits(monkeypatch):
    monkeypatch.setattr(interactive, "prepare", MagicMock(side_effect=RuntimeError("preflight failed")))
    submit = MagicMock()
    monkeypatch.setattr(interactive.subprocess, "run", submit)
    assert interactive.main([]) == 1
    submit.assert_not_called()


@pytest.mark.parametrize("prepare_only", [True, False])
def test_submission(tmp_path, monkeypatch, prepare_only):
    worker = tmp_path / "run_interactive_worker.sh"
    monkeypatch.setattr(interactive, "prepare", lambda args, root: worker)
    submit = MagicMock(return_value=subprocess.CompletedProcess([], 0))
    monkeypatch.setattr(interactive.subprocess, "run", submit)
    flags = ["-q", "open_training", "-n", "2"]
    assert interactive.main(flags + (["--prepare-only"] if prepare_only else [])) == 0
    hope = worker.with_name("run_v1.hope")
    assert "queue = root.zw05_training_cluster.hadoop-peisongpa.open_training" in hope.read_text()
    if prepare_only:
        submit.assert_not_called()
    else:
        submit.assert_called_once_with(["hope", "run", str(hope), "--creator=xiachunxuan"], cwd=tmp_path, check=False)


@pytest.fixture
def rebinder(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    spec = importlib.util.spec_from_file_location("interactive_rebind", HERE / "rebind.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rebind_rejects_legacy_before_authorizing(tmp_path, monkeypatch, rebinder):
    authorize = MagicMock()
    monkeypatch.setattr(rebinder, "authorize_relay", authorize)
    with pytest.raises(ValueError, match="Legacy allocation"):
        rebinder.rebind(tmp_path)
    authorize.assert_not_called()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("fail", [False, True])
def test_rebind_publication_and_authorization(prepared_environment, monkeypatch, rebinder, fail):
    root, home, process, run = prepared_environment
    allocation = interactive.prepare(interactive.parse_args([]), root).parent
    config = allocation / ".secrets/relay.conf"
    previous = config.read_text()
    previous_key = allocation / f".secrets/relay_known_hosts.{previous.split()[1]}"
    previous_key_text = previous_key.read_text()
    authorized = home / ".ssh/authorized_keys"
    # Simulate a replacement machine with unrelated existing authorizations.
    authorized.write_text("ssh-ed25519 unrelated-key keep-me\n")
    monkeypatch.setattr(interactive.subprocess, "check_output", lambda *a, **k: "10.0.0.2\n")
    monkeypatch.setattr(rebinder, "worker_reachable", lambda *a: True)
    process.poll.return_value = 255 if fail else None
    if fail:
        with pytest.raises(RuntimeError, match="authentication/forwarding failed"):
            rebinder.rebind(allocation)
        assert config.read_text() == previous
    else:
        assert rebinder.rebind(allocation) == 0
        assert config.read_text().split()[0] == "10.0.0.2"
        assert config.read_text().split()[1] != previous.split()[1]
        current = config.read_text()
        assert rebinder.rebind(allocation) == 0
        assert config.read_text() == current  # Idempotent, no tunnel replacement.
    assert previous_key.read_text() == previous_key_text
    auth = authorized.read_text()
    assert auth.startswith("ssh-ed25519 unrelated-key keep-me\n")
    assert auth.count("hope_interactive_") == 1
    assert 'permitlisten="127.0.0.1:24001"' in auth
    assert 'command="/bin/false"' in auth


def test_rebind_timeout_keeps_published_config(prepared_environment, monkeypatch, rebinder, capsys):
    root, home, process, run = prepared_environment
    allocation = interactive.prepare(interactive.parse_args([]), root).parent
    monkeypatch.setattr(interactive.subprocess, "check_output", lambda *a, **k: "10.0.0.2\n")
    assert rebinder.rebind(allocation, wait_timeout=0) == 1
    assert (allocation / ".secrets/relay.conf").read_text().startswith("10.0.0.2 ")
    assert "Workers will keep retrying" in capsys.readouterr().out


def test_rebind_rejects_old_running_worker(prepared_environment, rebinder):
    root, home, process, run = prepared_environment
    allocation = interactive.prepare(interactive.parse_args([]), root).parent
    (allocation / "state/worker-0.status").write_text("phase=reconnecting\n")
    with pytest.raises(ValueError, match="cannot hot-upgrade"):
        rebinder.rebind(allocation)


def test_rebind_requires_actual_worker_login(prepared_environment, monkeypatch, rebinder):
    root, home, process, run = prepared_environment
    allocation = interactive.prepare(interactive.parse_args([]), root).parent
    relay, generation = (allocation / ".secrets/relay.conf").read_text().split()
    status = allocation / "state/worker-0.status"
    status.write_text(f"phase=tunnel_running\nrelay_generation={generation}\nrelay={relay}:24000\n")
    login = MagicMock(return_value=subprocess.CompletedProcess([], 255))
    monkeypatch.setattr(rebinder.subprocess, "run", login)
    assert not rebinder.worker_reachable(allocation, 0, relay, generation)
    command = login.call_args.args[0]
    assert "StrictHostKeyChecking=yes" in command
    assert "-T" in command
    login.return_value.returncode = 0
    assert rebinder.worker_reachable(allocation, 0, relay, generation)
    assert not rebinder.worker_reachable(allocation, 0, relay, "f" * 32)


def test_preflight_checks_all_ports(prepared_environment, monkeypatch):
    root, home, process, run = prepared_environment
    popen = MagicMock(return_value=process)
    monkeypatch.setattr(interactive.subprocess, "Popen", popen)
    interactive.prepare(interactive.parse_args([]), root)
    command = popen.call_args.args[0]
    assert "127.0.0.1:24000:127.0.0.1:9" in command
    assert "127.0.0.1:24001:127.0.0.1:9" in command


def test_rebind_resumes_partial_takeover(prepared_environment, monkeypatch, rebinder):
    root, home, process, run = prepared_environment
    allocation = interactive.prepare(interactive.parse_args([]), root).parent
    previous = (allocation / ".secrets/relay.conf").read_text()
    reachable = MagicMock(side_effect=[True, False, True, True])
    monkeypatch.setattr(rebinder, "worker_reachable", reachable)
    publish = MagicMock()
    monkeypatch.setattr(rebinder, "publish_relay", publish)
    assert rebinder.rebind(allocation) == 0
    publish.assert_not_called()
    assert (allocation / ".secrets/relay.conf").read_text() == previous


def test_rebind_port_conflict_preserves_config(prepared_environment, monkeypatch, rebinder):
    root, home, process, run = prepared_environment
    allocation = interactive.prepare(interactive.parse_args([]), root).parent
    config = allocation / ".secrets/relay.conf"
    previous = config.read_text()
    monkeypatch.setattr(interactive.subprocess, "check_output", lambda *a, **k: "10.0.0.2\n")
    interactive.socket.socket.return_value.__enter__.return_value.bind.side_effect = OSError(
        errno.EADDRINUSE, "port in use"
    )
    with pytest.raises(RuntimeError, match="occupied"):
        rebinder.rebind(allocation)
    assert config.read_text() == previous


def test_auto_ports_skip_listeners_and_saved_allocations(prepared_environment):
    root, home, process, run = prepared_environment
    # An old job is disconnected (no listener/status) but still owns these ports.
    old = root / "output/interactive/old"
    old.mkdir(parents=True)
    (old / "run_interactive_worker.sh").write_text("export PORT_BASE=24000\nexport WORKERS=2\n")

    def bind(address):
        if address[1] == 24003:
            raise OSError(errno.EADDRINUSE, "another service is listening")

    interactive.socket.socket.return_value.__enter__.return_value.bind.side_effect = bind
    worker = interactive.prepare(interactive.parse_args(["-n", "3"]), root)
    assert "export PORT_BASE=24004\n" in worker.read_text()
    assert "export PORT_BASE=24004\n" in (worker.parent / "connect.sh").read_text()
    auth = (home / ".ssh/authorized_keys").read_text()
    for port in range(24004, 24007):
        assert f'permitlisten="127.0.0.1:{port}"' in auth


def test_concurrent_preparations_reserve_distinct_ranges(prepared_environment, monkeypatch):
    root, home, process, run = prepared_environment
    original = interactive.prepare_allocation
    barrier = threading.Barrier(2)

    def delayed_prepare(*args):
        # Expose the selection/persistence race if the allocation lock is removed.
        time.sleep(0.1)
        return original(*args)

    monkeypatch.setattr(interactive, "prepare_allocation", delayed_prepare)

    def submit(_):
        barrier.wait(timeout=5)
        return interactive.prepare(interactive.parse_args(["-n", "3"]), root)

    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = list(pool.map(submit, range(2)))
    bases = [
        line for worker in workers for line in worker.read_text().splitlines() if line.startswith("export PORT_BASE=")
    ]
    assert sorted(bases) == ["export PORT_BASE=24000", "export PORT_BASE=24003"]


def test_manual_ports_remain_supported_and_do_not_override_reservations(prepared_environment):
    root, home, process, run = prepared_environment
    args = interactive.parse_args(["-n", "3", "--port-base", "25000"])
    worker = interactive.prepare(args, root)
    assert "export PORT_BASE=25000\n" in worker.read_text()
    with pytest.raises(ValueError, match="reserved"):
        interactive.prepare(args, root)


def test_auto_ports_exhaustion_and_resource_error(tmp_path, monkeypatch):
    # A large requested range has exactly one candidate; no out-of-range fallback.
    check = MagicMock(side_effect=RuntimeError("occupied"))
    monkeypatch.setattr(interactive, "check_local_ports", check)
    with pytest.raises(RuntimeError, match="No contiguous range"):
        interactive.select_port_base(tmp_path, 65536 - 24000)
    check.assert_called_once_with(24000, 65536 - 24000)
    check.side_effect = OSError(errno.EMFILE, "too many open files")
    with pytest.raises(OSError, match="too many open files"):
        interactive.select_port_base(tmp_path, 3)
