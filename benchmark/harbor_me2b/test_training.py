import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from examples.tmax.sandbox import HarborSandbox
from examples.tmax.tasks import inspect_task
from harbor_me2b.build_source import source_template


@pytest.fixture
def task(tmp_path):
    task = tmp_path / "task"
    (task / "environment").mkdir(parents=True)
    (task / "tests").mkdir()
    (task / "instruction.md").write_text("Solve the task")
    (task / "task.toml").write_text('version = "1.0"\n[environment]\ncpus = 1\n')
    (task / "environment/Dockerfile").write_text("FROM ubuntu:22.04\n")
    (task / "tests/test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    return task


def test_me2b_training_requires_matching_task_hash(task, tmp_path):
    _, digest = inspect_task(task)
    mapping = tmp_path / "templates.json"
    entry = {"template": "prepared", "docker_image": None, "official_environment": False, "task_sha256": digest}
    mapping.write_text(json.dumps({task.name: entry}))
    kwargs = dict(
        task_dir=task, task_sha256=digest, log_dir=tmp_path / "logs", backend="me2b", template_map=str(mapping)
    )
    with pytest.raises(ValueError, match="Modified base"):
        HarborSandbox(**kwargs)
    sandbox = HarborSandbox(**kwargs, allow_adapted_environment=True)
    assert sandbox.environment.template == "prepared"
    assert sandbox.environment.environment_name == task.name
    assert not sandbox.environment.capabilities.mounted
    with pytest.raises(ValueError, match="changed after qualification"):
        HarborSandbox(**kwargs, allow_adapted_environment=True, expected_template="old-template")
    entry["task_sha256"] = "stale"
    mapping.write_text(json.dumps({task.name: entry}))
    with pytest.raises(ValueError, match="does not match"):
        HarborSandbox(**kwargs, allow_adapted_environment=True)


def test_explicit_training_timeouts_override_task_limits_without_mutating_assets(task, tmp_path):
    config = task / "task.toml"
    config.write_text(config.read_text() + "\n[agent]\ntimeout_sec = 600\n[verifier]\ntimeout_sec = 120\n")
    _, digest = inspect_task(task)
    env = HarborSandbox(task, digest, tmp_path / "logs", episode_timeout=1200, verifier_timeout_override=600)
    assert env.episode_timeout == 1200 and env.verifier_timeout == 600
    assert inspect_task(task)[1] == digest
    default = HarborSandbox(task, digest, tmp_path / "default")
    assert default.episode_timeout == 600 and default.verifier_timeout == 120


def test_tmax_path_extends_base_path_without_mutating_task(task):
    dockerfile = task / "environment/Dockerfile"
    dockerfile.write_text("FROM ubuntu:22.04\nENV PATH=/home/user/go/bin:$PATH\n")
    builder, _ = source_template(task, "ubuntu22", base_env={"PATH": "/usr/bin:/bin"})
    instructions = str(builder._template._instructions)
    assert "/home/user/go/bin:/usr/bin:/bin" in instructions
    assert "$PATH" in dockerfile.read_text()


@pytest.mark.asyncio
async def test_verifier_clears_remote_reward_before_running(task, tmp_path, monkeypatch):
    from harbor.verifier.verifier import Verifier

    sandbox = HarborSandbox.__new__(HarborSandbox)
    sandbox.verifier_timeout = 10
    sandbox.task = SimpleNamespace(config=SimpleNamespace(verifier=SimpleNamespace(user="root")))
    from contextlib import nullcontext

    sandbox.environment = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(return_code=0)),
        with_default_user=lambda user: nullcontext(),
    )
    sandbox.paths = SimpleNamespace(
        trial_dir=tmp_path, reward_text_path=tmp_path / "reward.txt", reward_json_path=tmp_path / "reward.json"
    )
    sandbox.paths.reward_text_path.write_text("1")
    monkeypatch.setattr(Verifier, "__init__", lambda *a, **k: None)
    monkeypatch.setattr(Verifier, "verify", AsyncMock(return_value=SimpleNamespace(rewards={"reward": 0})))
    assert await sandbox.verify() == 0
    command = sandbox.environment.exec.await_args.args[0]
    assert "rm -f /logs/verifier/reward.txt /logs/verifier/reward.json" in command
    assert not sandbox.paths.reward_text_path.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "infrastructure", "cancel"])
async def test_failed_verifier_preserves_logs_and_never_publishes_reward(tmp_path, monkeypatch, failure):
    from contextlib import nullcontext

    from harbor.verifier.verifier import Verifier

    sandbox = HarborSandbox.__new__(HarborSandbox)
    sandbox.verifier_timeout = 0.05
    sandbox.diagnostic_timeout = 0.2
    sandbox.task = SimpleNamespace(config=SimpleNamespace(verifier=SimpleNamespace(user="root")))
    sandbox.paths = SimpleNamespace(
        trial_dir=tmp_path,
        verifier_dir=tmp_path / "verifier",
        reward_text_path=tmp_path / "verifier/reward.txt",
        reward_json_path=tmp_path / "verifier/reward.json",
    )
    sandbox.paths.verifier_dir.mkdir()
    started = asyncio.Event()

    async def verify(self):
        started.set()
        if failure == "infrastructure":
            raise RuntimeError("backend disconnected")
        await asyncio.Event().wait()

    async def download(source, target):
        target.write_text("partial verifier output")

    sandbox.environment = SimpleNamespace(
        exec=AsyncMock(return_value=SimpleNamespace(return_code=0)),
        with_default_user=lambda user: nullcontext(),
        capabilities=SimpleNamespace(mounted=False),
        download_file=AsyncMock(side_effect=download),
    )
    monkeypatch.setattr(Verifier, "__init__", lambda *a, **k: None)
    monkeypatch.setattr(Verifier, "verify", verify)
    running = asyncio.create_task(sandbox.verify())
    await started.wait()
    expected = {"timeout": TimeoutError, "infrastructure": RuntimeError, "cancel": asyncio.CancelledError}[failure]
    if failure == "cancel":
        running.cancel()
    with pytest.raises(expected):
        await running
    assert (sandbox.paths.verifier_dir / "test-stdout.txt").read_text() == "partial verifier output"
    assert not (tmp_path / "score.json").exists()
    status = json.loads((tmp_path / "verifier_status.json").read_text())
    assert status["error"] == expected.__name__ and status["stage"] == "verify"


@pytest.mark.asyncio
async def test_diagnostic_download_is_bounded_and_preserves_original_error(tmp_path, monkeypatch):

    sandbox = HarborSandbox.__new__(HarborSandbox)
    sandbox.verifier_timeout, sandbox.diagnostic_timeout = 1, 0.02
    sandbox.paths = SimpleNamespace(
        trial_dir=tmp_path,
        verifier_dir=tmp_path,
        reward_text_path=tmp_path / "reward.txt",
        reward_json_path=tmp_path / "reward.json",
    )

    async def stalled_download(*args):
        await asyncio.Event().wait()

    sandbox.environment = SimpleNamespace(
        exec=AsyncMock(side_effect=RuntimeError("original failure")),
        capabilities=SimpleNamespace(mounted=False),
        download_file=stalled_download,
    )
    with pytest.raises(RuntimeError, match="original failure"):
        await asyncio.wait_for(sandbox.verify(), timeout=0.5)
    status = json.loads((tmp_path / "verifier_status.json").read_text())
    assert status["diagnostic_error"] == "TimeoutError"


def test_download_unpack_is_atomic_and_checks_existing_contents(tmp_path):
    import tarfile

    from harbor_me2b.download_training import unpack

    original = tmp_path / "original"
    original.mkdir()
    (original / "instruction.md").write_text("task")
    archive = tmp_path / "archive.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(original, arcname=".")
    target = tmp_path / "target"
    digest = unpack(archive, tmp_path / "staging", target)
    assert (target / "instruction.md").read_text() == "task"
    assert unpack(archive, tmp_path / "staging2", target) == digest
    (target / "instruction.md").write_text("different")
    with pytest.raises(ValueError, match="differs from pinned"):
        unpack(archive, tmp_path / "staging3", target)


def test_transient_build_retries_keep_platform_cache(monkeypatch):
    from unittest.mock import Mock

    from harbor_me2b import build_training

    build = Mock(side_effect=[RuntimeError("connection reset by peer"), "ready"])
    monkeypatch.setattr(build_training.Template, "build", build)
    monkeypatch.setattr(build_training.time, "sleep", lambda _: None)
    assert build_training.cached_build("builder", attempts=3, alias="ubuntu-22") == "ready"
    assert build.call_count == 2
    assert all(call.kwargs["skip_cache"] is False for call in build.call_args_list)
    build.side_effect = ValueError("unsupported Dockerfile")
    build.reset_mock()
    with pytest.raises(ValueError, match="unsupported"):
        build_training.cached_build("builder", attempts=3, alias="ubuntu-22")
    assert build.call_count == 1


def test_tmp_script_is_restored_inside_consuming_run(task):
    path = task / "environment/Dockerfile"
    original = (
        "FROM ubuntu:22.04\nCOPY post_install.sh /tmp/post_install.sh\n"
        "RUN bash /tmp/post_install.sh && rm /tmp/post_install.sh\n"
    )
    path.write_text(original)
    (task / "environment/post_install.sh").write_text("echo setup\n")
    builder, info = source_template(task, "ubuntu-22", persist_tmp_scripts=True)
    instructions = builder._template._instructions
    runs = [x["args"][0] for x in instructions if str(x["type"]).upper().endswith("RUN")]
    assert any("cp -- /.harbor-build-scripts/" in cmd and "bash /tmp/post_install.sh" in cmd for cmd in runs)
    assert info["persist_tmp_scripts"] is True
    assert path.read_text() == original
    path.write_text(original.replace("COPY post_install.sh", "COPY ../post_install.sh"))
    with pytest.raises(ValueError, match="outside build context"):
        source_template(task, "ubuntu-22", persist_tmp_scripts=True)


def test_build_log_disconnect_resumes_same_build(monkeypatch):
    from unittest.mock import Mock

    import httpx

    from harbor_me2b import build_training

    def submit(*args, **kwargs):
        kwargs["on_build_logs"](SimpleNamespace(message="Template created with ID: existing, Build ID: running"))
        raise httpx.RemoteProtocolError("Server disconnected")

    submit_mock = Mock(side_effect=submit)
    status = Mock(return_value=SimpleNamespace(log_entries=[], status=SimpleNamespace(value="ready")))
    monkeypatch.setattr(build_training.Template, "build", submit_mock)
    monkeypatch.setattr(build_training.Template, "get_build_status", status)
    monkeypatch.setattr(build_training.time, "sleep", lambda _: None)
    result = build_training.cached_build("builder", attempts=3, alias="task")
    assert result.template_id == "existing"
    assert result.build_id == "running"
    submit_mock.assert_called_once()
    assert submit_mock.call_args.kwargs["skip_cache"] is False


def test_subset_qualification_rejects_pytest_collection_errors(tmp_path):
    from harbor_me2b.prepare_training import validate_pytest

    verifier = tmp_path / "verifier"
    verifier.mkdir()
    stdout = verifier / "test-stdout.txt"
    report = {"no_op": 0, "no_op_trial": str(tmp_path)}
    stdout.write_text("collected 1 item / 1 error\nERROR collecting tests\nModuleNotFoundError")
    with pytest.raises(ValueError, match="infrastructure/collection"):
        validate_pytest(report)
    stdout.write_text("collected 2 items\nFAILED test_answer\n=== 1 failed, 1 passed in 0.1s ===")
    validate_pytest(report)
    assert report["pytest_executed"]


def test_build_proxy_is_scoped_to_run_and_keeps_task_source(task):
    path = task / "environment/Dockerfile"
    original = "FROM ubuntu:22.04\nRUN echo setup\n"
    path.write_text(original)
    builder, info = source_template(task, "ubuntu-22", run_env={"https_proxy": "http://proxy:8412"})
    instructions = builder._template._instructions
    runs = [x["args"][0] for x in instructions if str(x["type"]).upper().endswith("RUN")]
    assert "env https_proxy=http://proxy:8412 bash -c 'echo setup'" in runs
    assert path.read_text() == original
    assert info["build_run_env"] == {"https_proxy": "http://proxy:8412"}


def test_preinstalled_script_requires_exact_hash_and_keeps_task_delta(task):
    import hashlib

    script = task / "environment/base_install.sh"
    script.write_text("apt-get install -y python3\n")
    sha = hashlib.sha256(script.read_bytes()).hexdigest()
    (task / "environment/Dockerfile").write_text(
        "FROM ubuntu:22.04\nCOPY base_install.sh /tmp/base_install.sh\n"
        "RUN bash /tmp/base_install.sh && rm /tmp/base_install.sh\nRUN echo task-specific\n"
    )
    builder, info = source_template(task, "ubuntu-22-devtools", installed_scripts={"base_install.sh": sha})
    instructions = str(builder._template._instructions)
    assert "base_install.sh" not in instructions
    assert "task-specific" in instructions
    assert info["preinstalled_scripts"] == {"base_install.sh": sha}
    script.write_text("changed\n")
    with pytest.raises(ValueError, match="hash does not match"):
        source_template(task, "ubuntu-22-devtools", installed_scripts={"base_install.sh": sha})


def test_native_verifier_timeout_can_exceed_default_cap(task, tmp_path):
    config = task / "task.toml"
    config.write_text(config.read_text() + "\n[verifier]\ntimeout_sec = 1800\n")
    _, digest = inspect_task(task)
    env = HarborSandbox(task, digest, tmp_path / "logs", verifier_timeout=None)
    assert env.verifier_timeout == 1800
