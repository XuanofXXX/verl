# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise ALFWorld's subprocess RPC without loading the simulator."""

import os
import subprocess
import sys

import pytest

from verl.experimental.agent_loop.alfworld_env import ALFWorldProcessEnvironment


@pytest.fixture
def process_env(monkeypatch):
    popen = subprocess.Popen
    server = """
import json
import os
import sys
for line in sys.stdin:
    request = json.loads(line)
    action = request.get("action")
    if action == "cache_environment":
        print(json.dumps({"result": {key: os.environ.get(key) for key in [
            "VERL_SKIP_RUNTIME_CACHE_ISOLATION", "TRITON_CACHE_DIR"
        ]}}), flush=True)
        continue
    if action == "timeout":
        continue
    if action == "eof":
        break
    if action == "error":
        response = {"error": "planner failed"}
    else:
        response = {"result": request["command"]}
    print(json.dumps(response), flush=True)
"""
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kwargs: popen([sys.executable, "-c", server], **kwargs))
    env = ALFWorldProcessEnvironment("unused", timeout=5)
    try:
        yield env
    finally:
        env.close()
        assert env.process.poll() is not None
        assert env.process.stdin.closed and env.process.stdout.closed


def test_requests_support_pipe_descriptors_above_select_limit(process_env):
    fcntl = pytest.importorskip("fcntl")
    # Duplicate only this pipe, without opening thousands of files or touching
    # another process's descriptors. The old select() implementation fails here.
    high_fd = fcntl.fcntl(process_env.process.stdout, fcntl.F_DUPFD_CLOEXEC, 2048)
    process_env.process.stdout.close()
    process_env.process.stdout = os.fdopen(high_fd)
    assert process_env.reset() == "reset"
    assert process_env.step("look") == "step"


@pytest.mark.parametrize(
    "action,error,message",
    [
        ("timeout", TimeoutError, "exceeded"),
        ("eof", RuntimeError, "closed its response pipe"),
        ("error", RuntimeError, "planner failed"),
    ],
)
def test_rpc_failures_remain_visible_and_cleanup(process_env, action, error, message):
    assert process_env.reset() == "reset"
    process_env.timeout = 0.05
    with pytest.raises(error, match=message):
        process_env.step(action)


def test_repeated_process_lifecycles_release_all_pipe_descriptors(process_env):
    from pathlib import Path

    fd_dir = Path("/proc/self/fd")
    if not fd_dir.exists():
        pytest.skip("Linux fd accounting")
    baseline = len(list(fd_dir.iterdir()))
    # Keep the fixture's process alive while creating/closing additional waves.
    for _ in range(3):
        environments = []
        try:
            for _ in range(16):
                environments.append(ALFWorldProcessEnvironment("unused", timeout=5))
            assert len(list(fd_dir.iterdir())) == baseline + 2 * len(environments)
            for env in environments:
                assert env.reset() == "reset"
        finally:
            for env in environments:
                env.close()
        assert len(list(fd_dir.iterdir())) == baseline


def test_broken_stdin_does_not_skip_process_and_stdout_cleanup():
    from types import SimpleNamespace
    from unittest.mock import Mock

    env = ALFWorldProcessEnvironment.__new__(ALFWorldProcessEnvironment)
    env.process = SimpleNamespace(
        stdin=SimpleNamespace(close=Mock(side_effect=BrokenPipeError)),
        stdout=SimpleNamespace(close=Mock()),
        wait=Mock(),
    )
    env.close()
    env.process.wait.assert_called_once_with(timeout=5)
    env.process.stdout.close.assert_called_once_with()


def test_cpu_child_skips_cache_isolation_without_changing_parent(process_env, monkeypatch, tmp_path):
    monkeypatch.delenv("VERL_SKIP_RUNTIME_CACHE_ISOLATION", raising=False)
    inherited_cache = str(tmp_path / "parent-triton")
    monkeypatch.setenv("TRITON_CACHE_DIR", inherited_cache)
    env = ALFWorldProcessEnvironment("unused", timeout=5)
    try:
        assert env.step("cache_environment") == {
            "VERL_SKIP_RUNTIME_CACHE_ISOLATION": "1",
            "TRITON_CACHE_DIR": inherited_cache,
        }
        assert "VERL_SKIP_RUNTIME_CACHE_ISOLATION" not in os.environ
        assert os.environ["TRITON_CACHE_DIR"] == inherited_cache
        assert not (tmp_path / "parent-triton").exists()
    finally:
        env.close()
