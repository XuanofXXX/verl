# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise actual tracking adapters under transient and permanent failures."""

import json
import sys
from unittest.mock import MagicMock, Mock

import pytest

from verl.utils.tracking import DapoFilteredRewardTableLogger, Tracking, ValidationGenerationsLogger
from verl.utils.wandb_retry import WandbRetryExhausted, is_retryable_wandb_error, retry_wandb, wait_wandb


def html_403():
    cause = RuntimeError("<!doctype html><title>403</title>403 Forbidden token=secret")
    error = RuntimeError("credential verification failed")
    error.__cause__ = cause
    return error


@pytest.fixture
def sdk(monkeypatch, tmp_path):
    wandb = MagicMock()
    wandb.__version__ = "0.31.0"
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setenv("VERL_WANDB_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("VERL_WANDB_RETRY_DELAY", "0")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.delenv("WANDB_RUN_ID", raising=False)
    monkeypatch.delenv("WANDB_RESUME", raising=False)
    return wandb


def test_retry_uses_increasing_delay_without_exposing_exception_text(monkeypatch, caplog):
    monkeypatch.setenv("VERL_WANDB_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("VERL_WANDB_RETRY_DELAY", "2")
    sleep = Mock()
    monkeypatch.setattr("verl.utils.wandb_retry.time.sleep", sleep)
    action = Mock(side_effect=[html_403(), html_403(), "ok"])
    assert retry_wandb("test", action) == "ok"
    assert [x.args[0] for x in sleep.call_args_list] == [2, 3]
    assert "secret" not in caplog.text


@pytest.mark.parametrize("error", [ValueError("bad table columns"), RuntimeError("PERMISSION_ERROR HTTP 403")])
def test_permanent_errors_are_retried_ten_times_by_default(sdk, monkeypatch, error):
    monkeypatch.delenv("VERL_WANDB_MAX_ATTEMPTS")
    action = Mock(side_effect=error)
    with pytest.raises(type(error), match=str(error)):
        retry_wandb("test", action)
    assert action.call_count == 10


@pytest.mark.parametrize("error", [TimeoutError(), ConnectionError(), RuntimeError("HTTP 503"), html_403()])
def test_transient_errors_are_recognized(error):
    assert is_retryable_wandb_error(error)


def test_init_restarts_service_and_preserves_run_id(sdk, monkeypatch):
    monkeypatch.setenv("WANDB_RUN_ID", "same-run")
    calls = []

    def init(**kwargs):
        calls.append(dict(kwargs))
        if len(calls) < 3:
            raise html_403()
        return sdk.run

    sdk.init.side_effect = init
    tracking = Tracking("test", "test", "wandb")
    wait_wandb(timeout=10)
    assert [x["id"] for x in calls] == ["same-run"] * 3
    assert "resume" not in calls[0]
    assert calls[1]["resume"] == calls[2]["resume"] == "allow"
    assert sdk.teardown.call_count == 2
    tracking.finish()
    wait_wandb(timeout=10)


def test_init_exhaustion_records_offline_with_same_run_id(sdk):
    calls = []

    def init(**kwargs):
        calls.append(dict(kwargs))
        if kwargs.get("mode") != "offline":
            raise html_403()

    sdk.init.side_effect = init
    tracking = Tracking("test", "test", "wandb")
    wait_wandb(timeout=10)
    assert len(calls) == 4 and calls[-1]["mode"] == "offline"
    assert len({x["id"] for x in calls}) == 1
    assert sdk.teardown.call_count == 3
    tracking.finish()
    wait_wandb(timeout=10)


def test_init_preserves_explicit_auto_resume(sdk, monkeypatch):
    monkeypatch.setenv("WANDB_RESUME", "auto")
    sdk.init.side_effect = [html_403(), sdk.run]
    tracking = Tracking("test", "test", "wandb")
    wait_wandb(timeout=10)
    assert sdk.init.call_count == 2
    for entry in sdk.init.call_args_list:
        assert "id" not in entry.kwargs and "resume" not in entry.kwargs
    tracking.finish()
    wait_wandb(timeout=10)


def test_init_permission_error_is_not_silently_changed_to_offline(sdk):
    sdk.init.side_effect = RuntimeError("permission denied HTTP 403")
    with pytest.raises(RuntimeError, match="permission denied"):
        Tracking("test", "test", "wandb")._wandb_init_future.result(timeout=5)
        wait_wandb(timeout=10)
    assert sdk.init.call_count == 3
    assert sdk.teardown.call_count == 2


def test_scalar_exhaustion_keeps_other_backends_and_saves_record(sdk, tmp_path):
    tracking = Tracking("test", "test", "wandb")
    wait_wandb(timeout=10)
    other = Mock()
    tracking.logger["swanlab"] = other
    sdk.log.side_effect = html_403()
    tracking.log({"loss": 0.25}, step=7)
    wait_wandb(timeout=10)
    assert sdk.log.call_count == 3
    other.log.assert_called_once_with(data={"loss": 0.25}, step=7)
    record = json.loads((tmp_path / "verl-wandb-fallback.jsonl").read_text())
    assert record == {"kind": "metrics", "step": 7, "data": {"loss": 0.25}}
    tracking.finish()
    wait_wandb(timeout=10)


def test_incremental_table_retries_without_adding_the_row_twice(sdk):
    sdk.log.side_effect = [html_403(), html_403(), None]
    table_logger = DapoFilteredRewardTableLogger()
    table_logger.log(["wandb"], {0.0: 3}, step=7)
    wait_wandb(timeout=10)
    sdk.Table.return_value.add_data.assert_called_once_with(7, "0:3")
    assert sdk.log.call_count == 3
    sdk.teardown.assert_not_called()


def test_validation_table_exhaustion_preserves_row(sdk, tmp_path):
    sdk.log.side_effect = html_403()
    ValidationGenerationsLogger().log(["wandb"], [["input", "output", 1.0]], step=2)
    wait_wandb(timeout=10)
    assert sdk.log.call_count == 3
    record = json.loads((tmp_path / "verl-wandb-fallback.jsonl").read_text())
    assert record["kind"] == "table"
    assert record["data"]["rows"] == [[2, "input", "output", 1.0]]


def test_finish_exhaustion_still_closes_other_backends(sdk):
    tracking = Tracking("test", "test", "wandb")
    wait_wandb(timeout=10)
    other = Mock()
    tracking.logger["swanlab"] = other
    sdk.finish.side_effect = html_403()
    tracking.finish()
    wait_wandb(timeout=10)
    tracking.finish()
    wait_wandb(timeout=10)
    assert sdk.finish.call_count == 3
    other.finish.assert_called_once()


def test_attempt_limit_reports_exhaustion(sdk):
    action = Mock(side_effect=html_403())
    with pytest.raises(WandbRetryExhausted):
        retry_wandb("test", action)
    assert action.call_count == 3


def test_real_sdk_table_survives_failure_during_artifact_serialization(monkeypatch, tmp_path):
    wandb = pytest.importorskip("wandb", minversion="0.20.0")
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("VERL_WANDB_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("VERL_WANDB_RETRY_DELAY", "0")
    tracking = Tracking("verl-test", "retry-artifact", "wandb")
    wait_wandb(timeout=10)
    run = wandb.run
    original_assert = run._assert_can_log_artifact
    attempts = []

    def assert_artifact(artifact):
        attempts.append(artifact)
        if len(attempts) < 3:
            raise html_403()
        return original_assert(artifact)

    monkeypatch.setattr(run, "_assert_can_log_artifact", assert_artifact)
    table_logger = DapoFilteredRewardTableLogger()
    try:
        table_logger.log(["wandb"], {0.0: 3}, step=7)
        wait_wandb(timeout=10)
        assert len(attempts) == 3
        assert table_logger._table.data == [[7, "0:3"]]
        # Earlier failed serializations must not consume the incremental row.
        assert table_logger._table._last_logged_idx == 0
        assert not (tmp_path / "verl-wandb-fallback.jsonl").exists()
    finally:
        tracking.finish()
        wait_wandb(timeout=10)


def test_init_permission_error_recovers_on_tenth_default_attempt(sdk, monkeypatch):
    monkeypatch.delenv("VERL_WANDB_MAX_ATTEMPTS")
    sdk.init.side_effect = [RuntimeError("HTTP 403 Forbidden")] * 9 + [sdk.run]
    tracking = Tracking("test", "test", "wandb")
    wait_wandb(timeout=10)
    assert sdk.init.call_count == 10
    assert sdk.teardown.call_count == 9
    tracking.finish()
    wait_wandb(timeout=10)


def test_backoff_is_capped(monkeypatch):
    monkeypatch.setenv("VERL_WANDB_MAX_ATTEMPTS", "6")
    monkeypatch.setenv("VERL_WANDB_RETRY_DELAY", "2")
    monkeypatch.setenv("VERL_WANDB_RETRY_MAX_DELAY", "5")
    sleep = Mock()
    monkeypatch.setattr("verl.utils.wandb_retry.time.sleep", sleep)
    action = Mock(side_effect=[html_403()] * 5 + ["ok"])
    assert retry_wandb("test", action) == "ok"
    assert [call.args[0] for call in sleep.call_args_list] == [2, 3, 4.5, 5, 5]


@pytest.mark.parametrize("operation", ["init", "log", "finish"])
def test_retry_wait_does_not_block_caller_and_preserves_order(sdk, monkeypatch, operation):
    from threading import Event, get_ident

    entered, release = Event(), Event()
    main_thread = get_ident()
    worker_threads = []

    def sleep(delay):
        worker_threads.append(get_ident())
        entered.set()
        assert release.wait(timeout=10)

    monkeypatch.setattr("verl.utils.wandb_retry.time.sleep", sleep)
    getattr(sdk, operation).side_effect = [html_403(), None]
    try:
        tracking = Tracking("test", "test", "wandb")
        tracking.log({"loss": 1}, step=1)
        tracking.finish()
        # All three public calls returned while the background worker is held.
        assert entered.wait(timeout=5)
        if operation == "init":
            sdk.log.assert_not_called()
            sdk.finish.assert_not_called()
        elif operation == "log":
            sdk.finish.assert_not_called()
        assert len(worker_threads) == 1
        assert worker_threads[0] != main_thread
    finally:
        release.set()
        wait_wandb(timeout=10)
    assert getattr(sdk, operation).call_count == 2
    sdk.log.assert_called_with(data={"loss": 1}, step=1)
    sdk.finish.assert_called_with(exit_code=0)
