"""Opt-in transport checks against a disposable company base sandbox."""

import asyncio
import os

import pytest
from harbor.models.task.config import EnvironmentConfig
from harbor.models.trial.paths import TrialPaths

from harbor_me2b import Me2BEnvironment


@pytest.mark.skipif(not os.environ.get("ME2B_LIVE_TEST"), reason="Set ME2B_LIVE_TEST=1 and E2B_API_KEY")
@pytest.mark.asyncio
async def test_live_transport_and_timeout(tmp_path):
    definition = tmp_path / "environment"
    definition.mkdir()
    environment = Me2BEnvironment(
        environment_dir=definition,
        environment_name="transport-probe",
        session_id="harbor-me2b-probe",
        trial_paths=TrialPaths(trial_dir=tmp_path / "trial"),
        task_env_config=EnvironmentConfig(workdir="/app"),
        template="base",
        sandbox_timeout=120,
    )
    try:
        await environment.start(force_build=False)
        source = tmp_path / "source"
        source.mkdir()
        (source / "empty").mkdir()
        (source / "binary").write_bytes(bytes(range(256)))
        (source / "executable").write_text("#!/bin/sh\necho executable-ok\n")
        (source / "executable").chmod(0o755)
        (source / "link").symlink_to("binary")
        await environment.upload_dir(source, "/app/path with spaces")
        result = await environment.exec("./executable", cwd="/app/path with spaces")
        assert result.stdout.strip() == "executable-ok"
        result = await environment.exec("printf '%s' \"$PROBE\"; echo err >&2; exit 7", env={"PROBE": "env-ok"})
        assert (result.stdout, result.stderr.strip(), result.return_code) == ("env-ok", "err", 7)
        target = tmp_path / "download"
        await environment.download_dir("/app/path with spaces", target)
        assert (target / "binary").read_bytes() == bytes(range(256))
        assert (target / "empty").is_dir()
        assert (target / "link").is_symlink()
        assert (target / "executable").stat().st_mode & 0o111
        with pytest.raises(TimeoutError):
            await environment.exec("sleep 3; touch /tmp/should-not-exist", timeout_sec=0.2)
        await asyncio.sleep(3.5)
        assert (await environment.exec("test ! -e /tmp/should-not-exist")).return_code == 0
    finally:
        await environment.stop(delete=True)
