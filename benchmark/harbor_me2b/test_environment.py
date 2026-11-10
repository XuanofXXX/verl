import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from harbor.models.task.config import EnvironmentConfig, NetworkPolicy
from harbor.models.trial.paths import TrialPaths
from me2b import CommandExitException

from harbor_me2b import Me2BEnvironment


@pytest.fixture
def environment(tmp_path):
    definition = tmp_path / "environment"
    definition.mkdir()
    (definition / "Dockerfile").write_text("FROM ubuntu:24.04\nWORKDIR /app\n")
    return Me2BEnvironment(
        environment_dir=definition,
        environment_name="test",
        session_id="test-session",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(env={"PERSIST": "task"}),
        persistent_env={"PERSIST": "trial"},
        template="test-template",
    )


@pytest.mark.asyncio
async def test_exec_preserves_failure_and_context(environment):
    handle = SimpleNamespace(
        wait=AsyncMock(
            side_effect=CommandExitException(
                stdout="partial",
                stderr="expected",
                exit_code=7,
                error="failed",
            )
        )
    )
    run = AsyncMock(return_value=handle)
    environment._sandbox = SimpleNamespace(commands=SimpleNamespace(run=run))
    with environment.with_default_user("user"), environment.scoped_exec_env({"PERSIST": "scope"}):
        result = await environment.exec("exit 7", env={"PERSIST": "command"})
    assert result.return_code == 7
    assert result.stdout == "partial"
    assert result.stderr == "expected"
    assert run.await_args.kwargs["cwd"] == "/app"
    assert run.await_args.kwargs["envs"] == {"PERSIST": "scope"}
    assert run.await_args.kwargs["user"] == "user"
    assert run.await_count == 1


@pytest.mark.asyncio
async def test_timeout_kills_command_without_replaying(environment):
    async def wait():
        await asyncio.Event().wait()

    handle = SimpleNamespace(wait=wait, kill=AsyncMock(), pid=123)
    run = AsyncMock(return_value=handle)
    environment._sandbox = SimpleNamespace(commands=SimpleNamespace(run=run))
    with pytest.raises(TimeoutError):
        await environment.exec("sleep 100", timeout_sec=0.01)
    handle.kill.assert_awaited_once()
    run.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [RuntimeError("Network preflight failed"), asyncio.CancelledError()])
async def test_failed_start_retains_sandbox_until_harbor_finalizes(environment, monkeypatch, failure):
    sandbox = SimpleNamespace(sandbox_id="recovery-test", kill=AsyncMock())
    monkeypatch.setenv("E2B_API_KEY", "test-only")
    monkeypatch.setattr("harbor_me2b.environment.AsyncSandbox.create", AsyncMock(return_value=sandbox))
    environment._checked = AsyncMock()
    environment.ensure_dirs = AsyncMock()
    environment._upload_environment_dir_after_start = AsyncMock()
    environment._prepare_runtime = AsyncMock(side_effect=failure)
    environment._collect_logs = AsyncMock()
    try:
        with pytest.raises(type(failure)) as caught:
            await environment.start(force_build=False)
        assert caught.value is failure
        # Harbor's recovery stage must still be able to access this instance.
        assert environment._require_sandbox() is sandbox
        sandbox.kill.assert_not_awaited()
        assert environment._lease_task is not None
    finally:
        await environment.stop(delete=True)
    sandbox.kill.assert_awaited_once()
    assert environment._sandbox is None
    assert environment._lease_task is None
    await environment.stop(delete=True)
    sandbox.kill.assert_awaited_once()


@pytest.mark.asyncio
async def test_stop_failure_retains_handle_for_retry(environment):
    sandbox = SimpleNamespace(kill=AsyncMock(side_effect=[RuntimeError("offline"), True]), sandbox_id="test")
    environment._sandbox = sandbox
    with pytest.raises(RuntimeError, match="offline"):
        await environment.stop(delete=True)
    assert environment._sandbox is sandbox
    await environment.stop(delete=True)
    assert environment._sandbox is None


@pytest.mark.asyncio
async def test_lease_renews_and_stops_before_sandbox_cleanup(environment):
    renewed = asyncio.Event()
    renew = AsyncMock(side_effect=lambda *args, **kwargs: renewed.set())
    kill = AsyncMock()
    environment.sandbox_timeout = 0.03
    environment._sandbox = SimpleNamespace(set_timeout=renew, kill=kill, sandbox_id="test")
    task = asyncio.create_task(environment._renew_lease())
    environment._lease_task = task
    await asyncio.wait_for(renewed.wait(), timeout=1)
    renew.assert_awaited_with(0.03, request_timeout=30)
    await environment.stop(delete=True)
    assert task.cancelled()
    assert environment._lease_task is None
    kill.assert_awaited_once()


def test_long_requested_lease_is_capped_to_platform_limit(environment):
    selected = Me2BEnvironment(
        environment_dir=environment.environment_dir,
        environment_name="test",
        session_id="test-session",
        trial_paths=environment.trial_paths,
        task_env_config=environment.task_env_config,
        template="test-template",
        sandbox_timeout=7200,
    )
    assert selected.sandbox_timeout == 3600


@pytest.mark.asyncio
async def test_build_flag_never_silently_uses_template(environment):
    with pytest.raises(ValueError, match="force_build"):
        await environment.start(force_build=True)


def test_allowlist_is_rejected(environment):
    with pytest.raises(ValueError):
        environment.validate_network_policy_support(
            NetworkPolicy(
                network_mode="allowlist",
                allowed_hosts=["example.com"],
            )
        )


def test_template_map_rejects_wrong_task_image(environment, tmp_path):
    path = tmp_path / "templates.json"
    path.write_text(json.dumps({"test": {"template": "wrong", "docker_image": "other-image"}}))
    with pytest.raises(ValueError, match="image mismatch"):
        Me2BEnvironment(
            environment_dir=environment.environment_dir,
            environment_name="test",
            session_id="test-session",
            trial_paths=environment.trial_paths,
            task_env_config=environment.task_env_config,
            template_map=str(path),
        )


def test_template_map_selects_per_task(environment, tmp_path):
    path = tmp_path / "templates.json"
    path.write_text(json.dumps({"test": {"template": "task-specific", "docker_image": None}}))
    selected = Me2BEnvironment(
        environment_dir=environment.environment_dir,
        environment_name="test",
        session_id="test-session",
        trial_paths=environment.trial_paths,
        task_env_config=environment.task_env_config,
        template_map=str(path),
    )
    assert selected.template == "task-specific"


def test_template_map_refuses_modified_base(environment, tmp_path):
    path = tmp_path / "templates.json"
    path.write_text(
        json.dumps(
            {
                "test": {
                    "template": "debian-substitute",
                    "docker_image": None,
                    "official_environment": False,
                }
            }
        )
    )
    with pytest.raises(ValueError, match="Modified base"):
        Me2BEnvironment(
            environment_dir=environment.environment_dir,
            environment_name="test",
            session_id="test-session",
            trial_paths=environment.trial_paths,
            task_env_config=environment.task_env_config,
            template_map=str(path),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command,retried",
    [
        ("tmux has-session -t terminus", True),
        ("tmux has-session -t terminus; touch /app/output", False),
        ("bash /tests/test.sh", False),
    ],
)
async def test_transport_retry_is_limited_to_health_checks(environment, command, retried):
    import httpcore

    broken = SimpleNamespace(
        wait=AsyncMock(side_effect=httpcore.RemoteProtocolError("disconnected")),
        kill=AsyncMock(),
        pid=7,
        stdout="partial output",
        stderr="",
    )
    good = SimpleNamespace(wait=AsyncMock(return_value=SimpleNamespace(stdout="", stderr="", exit_code=0)))
    run = AsyncMock(side_effect=[broken, good])
    environment._sandbox = SimpleNamespace(commands=SimpleNamespace(run=run))
    if retried:
        assert (await environment.exec(command)).return_code == 0
    else:
        with pytest.raises(httpcore.RemoteProtocolError):
            await environment.exec(command)
    assert run.await_count == (2 if retried else 1)
    broken.kill.assert_awaited_once()
    saved = list((environment.trial_paths.trial_dir / "infrastructure").glob("interrupted-*.txt"))
    assert "partial output" in saved[0].read_text()


@pytest.mark.asyncio
async def test_stop_recovers_logs_before_destroy_without_overwriting_results(environment):
    events = []

    async def download(source, target):
        events.append(source)
        assert "infrastructure/recovered" in str(target)

    async def kill():
        events.append("kill")

    environment._logs_ready = True
    environment.download_dir = AsyncMock(side_effect=download)
    environment._sandbox = SimpleNamespace(kill=kill, sandbox_id="test")
    await environment.stop(delete=True)
    assert events == ["/logs/verifier", "/logs/agent", "kill"]


@pytest.mark.asyncio
async def test_log_recovery_failure_does_not_prevent_sandbox_cleanup(environment):
    environment._logs_ready = True
    environment.download_dir = AsyncMock(side_effect=RuntimeError("offline"))
    kill = AsyncMock()
    environment._sandbox = SimpleNamespace(kill=kill, sandbox_id="test")
    await environment.stop(delete=True)
    kill.assert_awaited_once()
    assert environment.download_dir.await_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code,stderr,accepted",
    [
        (1, "tar: ./terminus_2.pane: file changed as we read it\n", True),
        (1, "tar: ./secret: Cannot open: Permission denied\n", False),
        (2, "tar: ./terminus_2.pane: file changed as we read it\n", False),
        (1, "tar: ./pane: file changed as we read it\ntar: disk full\n", False),
    ],
)
async def test_archive_accepts_only_changing_file_warning(environment, tmp_path, code, stderr, accepted):
    import io
    import tarfile

    from harbor.environments.base import ExecResult

    environment.exec = AsyncMock(
        side_effect=[
            ExecResult(stdout="", stderr=stderr, return_code=code),
            ExecResult(stdout="", stderr="", return_code=0),
        ]
    )

    async def download(source, target):
        with tarfile.open(target, "w:gz") as tar:
            info = tarfile.TarInfo("test-stdout.txt")
            info.size = 7
            tar.addfile(info, io.BytesIO(b"partial"))

    environment.download_file = AsyncMock(side_effect=download)
    if accepted:
        await environment.download_dir("/logs/verifier", tmp_path / "saved")
        assert (tmp_path / "saved/test-stdout.txt").read_text() == "partial"
    else:
        with pytest.raises(RuntimeError, match="Log archive failed"):
            await environment.download_dir("/logs/verifier", tmp_path / "saved")
        environment.download_file.assert_not_awaited()


@pytest.mark.asyncio
async def test_tmux_setup_failure_is_explicit_and_logged(environment):
    from harbor.environments.base import ExecResult

    environment.ensure_tmux = True
    environment.exec = AsyncMock(
        side_effect=[
            ExecResult(stdout="resources", stderr="", return_code=0),
            ExecResult(stdout="apt output", stderr="cannot fetch", return_code=1),
        ]
    )
    with pytest.raises(RuntimeError, match="Environment preparation failed"):
        await environment._prepare_runtime()
    assert (environment.trial_paths.trial_dir / "infrastructure/tmux-setup.txt").read_text() == "apt outputcannot fetch"


@pytest.mark.asyncio
async def test_network_probe_records_proxy_connect_status(environment):
    from harbor.environments.base import ExecResult

    environment.network_probe_urls = ["https://example.com/resource"]
    environment.exec = AsyncMock(
        side_effect=[
            ExecResult(stdout="resources", stderr="", return_code=0),
            ExecResult(stdout="curl installed", stderr="", return_code=0),
            ExecResult(stdout="http_code=000 connect_code=404", stderr="tunnel failed", return_code=22),
        ]
    )
    with pytest.raises(RuntimeError, match="Network preflight failed"):
        await environment._prepare_runtime()
    text = (environment.trial_paths.trial_dir / "infrastructure/network-0.txt").read_text()
    assert "connect_code=404" in text
    assert "--head" in environment.exec.await_args.args[0]
    assert "--max-time 30" in environment.exec.await_args.args[0]


@pytest.mark.asyncio
async def test_disk_tmpdir_keeps_explicit_override(environment):
    environment.disk_tmpdir = True
    run = AsyncMock(
        return_value=SimpleNamespace(wait=AsyncMock(return_value=SimpleNamespace(stdout="", stderr="", exit_code=0)))
    )
    environment._sandbox = SimpleNamespace(commands=SimpleNamespace(run=run))
    await environment.exec("true")
    assert run.await_args.kwargs["envs"]["TMPDIR"] == "/var/tmp/harbor-tmp"
    await environment.exec("true", env={"TMPDIR": "/custom"})
    assert run.await_args.kwargs["envs"]["TMPDIR"] == "/custom"


@pytest.mark.asyncio
async def test_cancellation_keeps_partial_output_and_original_exception(environment):
    handle = SimpleNamespace(
        wait=AsyncMock(side_effect=asyncio.CancelledError()),
        kill=AsyncMock(),
        pid=9,
        stdout="before cancellation",
        stderr="",
    )
    environment._sandbox = SimpleNamespace(commands=SimpleNamespace(run=AsyncMock(return_value=handle)))
    with pytest.raises(asyncio.CancelledError):
        await environment.exec("bash /tests/test.sh")
    handle.kill.assert_awaited_once()
    saved = list((environment.trial_paths.trial_dir / "infrastructure").glob("interrupted-*.txt"))
    assert "before cancellation" in saved[0].read_text()


@pytest.mark.asyncio
async def test_disk_tmpdir_works_without_any_environment_overlay(environment):
    environment.disk_tmpdir = True
    environment._persistent_env = {}
    run = AsyncMock(
        return_value=SimpleNamespace(wait=AsyncMock(return_value=SimpleNamespace(stdout="", stderr="", exit_code=0)))
    )
    environment._sandbox = SimpleNamespace(commands=SimpleNamespace(run=run))
    await environment.exec("true")
    assert run.await_args.kwargs["envs"] == {"TMPDIR": "/var/tmp/harbor-tmp"}
