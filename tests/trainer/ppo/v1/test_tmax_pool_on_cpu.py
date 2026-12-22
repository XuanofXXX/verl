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
    row.update(agent_name="terminal_bench_2", data_source="terminal_bench_2")
    assert dataset[4] is row
    hint.assert_called_once_with("/trials", "digest")


@pytest.mark.parametrize("holdout", [0, 1])
def test_v1_uses_all_tmax_for_training_and_pinned_terminal_bench_for_test(tmp_path, holdout):
    import json

    import pandas as pd
    import yaml

    from examples.tmax.prepare_agentic import TB2, check_splits, check_test_assets, prepare
    from examples.tmax.prepare_data import prepare as prepare_pool
    from examples.tmax.tasks import inspect_task

    def task(root, name):
        path = root / name
        (path / "tests").mkdir(parents=True)
        (path / "environment").mkdir()
        (path / "tests/test.sh").write_text("exit 0")
        (path / "instruction.md").write_text(f"Solve {name}")
        (path / "task.toml").write_text('[environment]\ndocker_image = "test-image"')
        return path

    pool, tasks, bench = tmp_path / "pool", tmp_path / "tasks", tmp_path / "bench"
    reports = {}
    for name in ("one", "two"):
        path = task(tasks, name)
        reports[str(path)] = {"task_sha256": inspect_task(path)[1], "no_op": 0, "oracle": 1}
    report = tmp_path / "report.json"
    report.write_text(json.dumps(reports))
    prepare_pool(tasks, pool, report, valid_size=holdout)
    assert (pool / "valid.parquet").exists() == bool(holdout)
    (pool / "subset.json").write_text(json.dumps({"count": 2, "valid_size": holdout, "tasks": ["one", "two"]}))
    (pool / "agent_loop.yaml").write_text(yaml.safe_dump([{"name": "tmax", "sandbox": {"template_pool": {}}}]))
    (pool / "trainer.yaml").write_text(
        yaml.safe_dump({"data": {"pool_agent_config": "old"}, "actor_rollout_ref": {"rollout": {"agent": {}}}})
    )
    path = task(bench, "three")
    mapping = tmp_path / "templates.json"
    mapping.write_text(json.dumps({"three": {"template": "pinned", "docker_image": "test-image"}}))
    prepare(pool, bench, mapping)

    output = pool / "agentic"
    cfg = OmegaConf.load(output / "trainer.yaml")
    train = pd.read_parquet(cfg.data.train_files)
    test = pd.read_parquet(cfg.data.val_files[0])
    assert len(train) == 2 and len(test) == 1
    check_splits(train, test)
    assert cfg.data.pool_agent_config == cfg.actor_rollout_ref.rollout.agent.agent_loop_config_path
    train_agent, test_agent = OmegaConf.load(cfg.data.pool_agent_config)
    assert "template_pool" in train_agent.sandbox and "template_pool" not in test_agent.sandbox
    assert test_agent.name == TB2 == test.agent_name[0]
    assert test.extra_info[0]["template"] == "pinned"
    assert test.extra_info[0]["task_sha256"] == inspect_task(path)[1]
    assert check_test_assets(train, cfg.data.val_files[0], test_agent.sandbox) == 1
    (path / "instruction.md").write_text("Changed after preparation")
    with pytest.raises(ValueError, match="Stale"):
        check_test_assets(train, cfg.data.val_files[0], test_agent.sandbox)
    test.at[0, "prompt"] = train.prompt[0]
    with pytest.raises(ValueError, match="Duplicate"):
        check_splits(train, test)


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
