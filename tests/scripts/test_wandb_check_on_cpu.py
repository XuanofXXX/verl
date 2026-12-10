# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Check the preflight's failure handling and exit boundary without network access."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from scripts.hope.check_wandb import check, check_with_retries, safe_url

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    run = MagicMock(url="https://wandb.ai/test/project/runs/probe", entity="test", project="project", id="probe")
    settings = SimpleNamespace(base_url="https://api.forge.coreweave.com")
    run.settings = settings
    run.dir = str(tmp_path / "wandb" / "run-probe" / "files")
    monkeypatch.setattr("scripts.hope.check_wandb.time.sleep", lambda _: None)
    wandb = SimpleNamespace(
        __version__="0.31.0",
        init=MagicMock(return_value=run),
        Settings=MagicMock(return_value=settings),
        Table=MagicMock(),
        Api=MagicMock(),
    )
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setenv("WANDB_API_KEY", "test-secret-key")
    monkeypatch.setenv("WANDB_MODE", "online")
    return wandb, run


def test_preflight_syncs_one_metric_in_an_independent_online_run(sdk, monkeypatch, tmp_path, capsys):
    wandb, run = sdk
    monkeypatch.setenv("WANDB_RUN_ID", "training-run")
    monkeypatch.setenv("WANDB_ENTITY", "team")
    result = check("project", tmp_path)
    assert result["status"] == "passed"
    assert result["base_url"] == "https://api.forge.coreweave.com"
    assert result["stages"] == ["init_ok", "scalar_queued", "finish_ok", "upload_ok"]
    kwargs = wandb.init.call_args.kwargs
    assert kwargs["id"] != "training-run" and kwargs["resume"] == "never"
    assert kwargs["entity"] == "team" and kwargs["project"] == "project"
    assert kwargs["mode"] == "online"
    wandb.Table.assert_not_called()
    wandb.Api.assert_not_called()
    run.log.assert_called_once_with({"connectivity/scalar": 1}, step=0, commit=True)
    run.finish.assert_called_once_with()
    assert json.loads((tmp_path / "result.json").read_text()) == result
    assert "test-secret-key" not in capsys.readouterr().out


def test_log_failure_is_reported_without_credentials(sdk, tmp_path, capsys):
    _, run = sdk
    cause = RuntimeError("HTTP 403 test-secret-key")
    error = ValueError("authentication failed: test-secret-key")
    error.__cause__ = cause
    run.log.side_effect = error
    result = check("project", tmp_path)
    assert result["status"] == "failed" and result["failed_stage"] == "scalar"
    assert result["exception_types"] == ["ValueError", "RuntimeError"]
    assert result["http_statuses"] == ["403"]
    run.finish.assert_called_once_with(exit_code=1)
    captured = capsys.readouterr()
    assert "test-secret-key" not in captured.out + captured.err + (tmp_path / "result.json").read_text()


@pytest.mark.parametrize(
    "message,retryable",
    [
        ("<!doctype html><title>403</title>403 Forbidden", True),
        ("HTTP 503 service unavailable", True),
        ("permission denied HTTP 403", False),
        ("invalid API key HTTP 401", False),
    ],
)
def test_preflight_classifies_recoverable_failures(sdk, tmp_path, message, retryable):
    wandb, _ = sdk
    wandb.init.side_effect = RuntimeError(message)
    assert check("project", tmp_path)["retryable"] is retryable


def test_queued_metric_is_insufficient_if_finish_times_out(sdk, tmp_path):
    _, run = sdk
    run.finish.side_effect = TimeoutError("sync timed out")
    result = check("project", tmp_path)
    assert result["status"] == "failed" and result["failed_stage"] == "finish"
    assert result["retryable"] is True
    assert result["stages"] == ["init_ok", "scalar_queued"]


@pytest.mark.parametrize("mode", ["offline", "disabled", "dryrun"])
def test_offline_preflight_does_not_claim_connectivity(sdk, monkeypatch, tmp_path, mode):
    wandb, _ = sdk
    monkeypatch.setenv("WANDB_MODE", mode)
    result = check("project", tmp_path)
    assert result["status"] == "skipped"
    wandb.init.assert_not_called()
    assert (tmp_path / "result.json").is_file()


def test_missing_credentials_fail_without_interactive_login(sdk, monkeypatch, tmp_path):
    wandb, _ = sdk
    monkeypatch.delenv("WANDB_API_KEY")
    result = check("project", tmp_path)
    assert result["status"] == "failed" and result["failed_stage"] == "configuration"
    wandb.init.assert_not_called()


def test_proxy_diagnostics_remove_userinfo_and_query():
    assert safe_url("http://user:password@proxy:8080/?token=secret") == "http://proxy:8080/"


def test_preflight_retries_in_distinct_processes_and_stops_on_success(monkeypatch, tmp_path):
    commands = []
    sleeps = []

    def run(command, **kwargs):
        commands.append(command)
        directory = Path(command[-1])
        result = {"status": "passed"} if len(commands) == 3 else {"status": "failed", "retryable": True}
        (directory / "result.json").write_text(json.dumps(result))
        return SimpleNamespace(returncode=0 if len(commands) == 3 else 1)

    monkeypatch.setattr("scripts.hope.check_wandb.subprocess.run", run)
    monkeypatch.setattr("scripts.hope.check_wandb.time.sleep", sleeps.append)
    result = check_with_retries("project", tmp_path)
    assert result["status"] == "passed"
    assert len(result["attempts"]) == 3 and sleeps == [2, 3]
    assert len({command[-1] for command in commands}) == 3
    assert all("--single-attempt" in command for command in commands)
    assert json.loads((tmp_path / "result.json").read_text()) == result


def test_preflight_retries_permanent_failures_ten_times_by_default(monkeypatch, tmp_path):
    def run(command, **kwargs):
        (Path(command[-1]) / "result.json").write_text(json.dumps({"status": "failed", "retryable": False}))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr("scripts.hope.check_wandb.subprocess.run", run)
    monkeypatch.setattr("scripts.hope.check_wandb.time.sleep", lambda _: None)
    result = check_with_retries("project", tmp_path)
    assert len(result["attempts"]) == 10 and result["status"] == "failed"


def test_preflight_timeout_is_bounded_and_retryable(monkeypatch, tmp_path):
    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr("scripts.hope.check_wandb.subprocess.run", run)
    monkeypatch.setattr("scripts.hope.check_wandb.time.sleep", lambda _: None)
    result = check_with_retries("project", tmp_path, max_attempts=2)
    assert len(result["attempts"]) == 2 and result["status"] == "failed"
    assert result["failed_stage"] == "attempt_timeout"


@pytest.mark.parametrize(
    "rank,only,enabled,check_return,expected_return,called,training",
    [
        ("0", "1", "0", "0", 0, True, False),
        ("0", "0", "1", "1", 1, True, False),
        ("0", "0", "1", "0", 0, True, True),
        ("0", "0", "0", "1", 0, False, True),
        ("1", "1", "1", "0", 0, False, False),
    ],
)
def test_template_preflight_exits_before_training(
    tmp_path, rank, only, enabled, check_return, expected_return, called, training
):
    source = (ROOT / "scripts/hope/qwen3_30a3b_template.sh").read_text()
    start = source.index("# W&B preflight runs before")
    end = source.index("########################### Data", start)
    assert end < source.index("ray stop -f")
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    python = fake_bin / "python3"
    python.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$CALL_LOG"\nexit "$CHECK_RETURN"\n')
    python.chmod(0o755)
    calls = tmp_path / "calls"
    env = dict(os.environ)
    env.update(
        PATH=str(fake_bin) + os.pathsep + env["PATH"],
        node_rank=rank,
        WANDB_CHECK_ONLY=only,
        WANDB_PREFLIGHT=enabled,
        WANDB_CHECK_DIR=str(tmp_path / "check"),
        SCRIPT_PATH=str(ROOT / "scripts/hope/qwen3_30a3b_template.sh"),
        CALL_LOG=str(calls),
        CHECK_RETURN=check_return,
    )
    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail\n" + source[start:end] + '\nrun_wandb_check\necho "TRAINING_STARTED"'],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == expected_return
    assert calls.exists() == called
    assert ("TRAINING_STARTED" in result.stdout) == training


@pytest.mark.parametrize(
    "message,status,retryable",
    [
        ("403 Forbidden <!doctype html><title>403</title>403 Forbidden", "403", True),
        ("HTTP 503 service unavailable", "503", True),
        ("HTTP 403 permission denied", "403", False),
        ("HTTP 401 invalid API key", "401", False),
    ],
)
def test_background_filestream_failure_is_reported(sdk, tmp_path, capsys, message, status, retryable):
    wandb, run = sdk
    log = Path(run.dir).parent / "logs" / "debug-internal.log"
    log.parent.mkdir(parents=True)
    log.write_text(
        json.dumps({"level": "ERROR+4", "msg": "filestream: fatal error: " + message + " test-secret-key"}) + "\n"
    )
    result = check("project", tmp_path)
    assert result["status"] == "failed" and result["failed_stage"] == "upload"
    assert result["http_statuses"] == [status]
    assert result["retryable"] is retryable
    wandb.Api.assert_not_called()
    captured = capsys.readouterr()
    assert "test-secret-key" not in captured.out + captured.err + (tmp_path / "result.json").read_text()


def test_unrelated_or_incomplete_sdk_log_does_not_fail_sync(sdk, tmp_path):
    _, run = sdk
    log = Path(run.dir).parent / "logs" / "debug-internal.log"
    log.parent.mkdir(parents=True)
    log.write_text('{"msg": "api: retrying HTTP 503"}\n{"unfinished":')
    assert check("project", tmp_path)["status"] == "passed"
