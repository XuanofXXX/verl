"""The V1 driver owns a single pool across warmup, train, validation and failure cleanup."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf


@pytest.mark.parametrize("fail", [False, True])
def test_v1_owns_dataset_context(monkeypatch, fail):
    import transfer_queue as tq

    from verl.trainer import main_ppo
    from verl.trainer.ppo import v1

    events = []

    @contextmanager
    def rollout_context():
        events.append("open")
        try:
            yield
        finally:
            events.append("close")

    def fit(manager):
        events.append("fit")
        if fail:
            raise RuntimeError("training failed")

    trainer = SimpleNamespace(init=Mock(), train_dataset=SimpleNamespace(rollout_context=rollout_context), fit=fit)
    monkeypatch.setattr(tq, "init", Mock())
    monkeypatch.setattr(tq, "close", lambda: events.append("tq.close"))
    monkeypatch.setattr(v1, "get_trainer_cls", lambda mode: lambda config: trainer)
    runner = main_ppo.TaskRunnerV1.__ray_metadata__.modified_class()
    monkeypatch.setattr(runner, "init_agent_loop_manager", Mock())
    config = OmegaConf.create({"transfer_queue": {}, "trainer": {"v1": {"trainer_mode": "separate_async"}}})
    if fail:
        with pytest.raises(RuntimeError, match="training failed"):
            runner.run(config)
    else:
        runner.run(config)
    assert events == ["open", "fit", "close", "tq.close"]


def test_v1_dataset_prefetch_preserves_prompt(monkeypatch):
    from examples.tmax import pool_dataset
    from verl.utils.dataset.rl_dataset import RLHFDataset, get_dataset_class

    config = OmegaConf.create(
        {
            "custom_cls": {"path": "pkg://examples.tmax.pool_dataset", "name": "PooledTMaxDataset"},
            "pool_log_dir": "/trials",
        }
    )
    dataset = object.__new__(get_dataset_class(config))
    dataset.config = config
    row = {"raw_prompt": [], "extra_info": {"task_sha256": "digest", "template": "historical"}}
    monkeypatch.setattr(RLHFDataset, "__getitem__", lambda self, index: row)
    hint = Mock()
    monkeypatch.setattr(pool_dataset, "prefetch", hint)
    assert dataset[3] is row
    hint.assert_called_once_with("/trials", "digest")


def test_coordinator_stops_with_inherited_pipe_open():
    import os
    import subprocess
    import sys
    from unittest.mock import patch

    from examples.tmax.pool_client import stop_coordinator

    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; assert sys.stdin.buffer.read(1) == b'Q'"],
        stdin=subprocess.PIPE,
    )
    inherited = os.dup(proc.stdin.fileno())
    try:
        wait = proc.wait
        with patch.object(proc, "wait", side_effect=lambda timeout: wait(timeout=3)):
            assert stop_coordinator(proc) == 0
    finally:
        os.close(inherited)
        if proc.poll() is None:
            proc.kill()
        proc.wait()
