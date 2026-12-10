# Copyright 2026 Individual Contributor
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from verl.utils.megatron import r3_profile


def test_actor_report_paths(tmp_path):
    opts = r3_profile.nsys_worker_options([0, 8], 16, tmp_path / "checkpoint")
    assert set(opts["nsight_by_rank"]) == {0, 8}
    assert opts["worker_env"]["VERL_R3_NSYS_RANKS"] == "0,8"
    assert (tmp_path / "nsys").is_dir()
    for rank, config in opts["nsight_by_rank"].items():
        assert config["o"] == str(tmp_path / "nsys" / f"actor_rank{rank}_%p")
        assert config["kill"] == "none"
        assert config["capture-range-end"] == "stop"
        assert config["nvtx-capture"] == r3_profile._CAPTURE
    with pytest.raises(ValueError):
        r3_profile.nsys_worker_options([16], 16, tmp_path / "checkpoint")


@pytest.mark.parametrize(
    "rank,forward_only,label,expected",
    [
        (0, False, "step=1 local=0", 3),
        (1, False, "step=1 local=0", 0),
        (0, True, "step=1 local=0", 0),
        (0, False, "step=1 local=1", 0),
        (0, False, "step=2 local=0", 0),
    ],
)
def test_schedule_capture(monkeypatch, rank, forward_only, label, expected):
    active, opened = [], []

    @contextmanager
    def mark(name):
        active.append(name)
        opened.append(name)
        try:
            yield
        finally:
            assert active.pop() == name

    monkeypatch.setenv("VERL_R3_PROFILE", "1")
    monkeypatch.setenv("VERL_R3_NSYS_RANKS", "0")
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(r3_profile, "_stamp", lambda: (0, None))
    monkeypatch.setattr(torch.cuda.nvtx, "range", mark)
    emit = Mock(side_effect=lambda **kw: nullcontext())
    monkeypatch.setattr(torch.autograd.profiler, "emit_nvtx", emit)
    engine = SimpleNamespace(
        module=[], tf_config=SimpleNamespace(pipeline_model_parallel_size=1), get_data_parallel_rank=lambda: 0
    )
    batches = iter([{"input_ids": torch.ones(1, 2)} for _ in range(4)])

    def forward(iterator):
        return next(iterator)["input_ids"], lambda x: x.sum()

    with r3_profile.profile_schedule(engine, forward, label, forward_only, 0) as schedule:
        for index in range(4):
            output, loss = schedule(batches)
            assert loss(output).item() == 2
            if index < expected:
                assert active[-1].startswith("after_loss")
            else:
                assert not active
    assert not active
    assert opened.count("forward") == opened.count("loss") == expected
    assert emit.call_count == opened.count(r3_profile._CAPTURE) == int(expected > 0)


def test_capture_closes_on_exception(monkeypatch):
    events = []

    @contextmanager
    def mark(name):
        events.append(name)
        try:
            yield
        finally:
            events.append("/" + name)

    monkeypatch.setattr(torch.cuda.nvtx, "range", mark)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    with pytest.raises(RuntimeError, match="failed"):
        with r3_profile._capture_first_three(Mock(side_effect=RuntimeError("failed")), "test") as forward:
            forward()
    assert events[-1] == "/" + r3_profile._CAPTURE


def test_full_update_capture_is_rank_scoped_and_closes_on_error(monkeypatch, tmp_path):
    opts = r3_profile.nsys_worker_options([2], 4, tmp_path / "checkpoint", full_update=True)
    name = opts["nsight_by_rank"][2]["nvtx-capture"]
    assert name != r3_profile._CAPTURE
    for key, value in opts["worker_env"].items():
        monkeypatch.setenv(key, value)
    active = []

    @contextmanager
    def mark(label):
        active.append(label)
        try:
            yield
        finally:
            assert active.pop() == label

    monkeypatch.setattr(torch.cuda.nvtx, "range", mark)
    monkeypatch.setattr(torch.autograd.profiler, "emit_nvtx", lambda **kw: nullcontext())
    monkeypatch.setattr("verl.utils.megatron.grad_finalize.trace_cuda_tail", nullcontext)
    label = "step=5 local=0"
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    with r3_profile.capture_actor_update(label):
        assert not active
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 2)
    with r3_profile.capture_actor_update(None):
        assert not active
    with pytest.raises(RuntimeError, match="optimizer failed"):
        with r3_profile.capture_actor_update(label):
            assert active == [name, label]
            raise RuntimeError("optimizer failed")
    assert not active


def test_full_update_marks_native_microbatches_without_r3(monkeypatch):
    from verl.utils.megatron import grad_finalize

    opened = []

    @contextmanager
    def mark(name):
        opened.append(name)
        yield

    monkeypatch.setattr(torch.cuda.nvtx, "range", mark)
    monkeypatch.setattr(grad_finalize, "capturing_update", lambda: True)
    monkeypatch.delenv("VERL_R3_PROFILE", raising=False)
    with r3_profile.profile_schedule(None, lambda x: x, None, False, None) as forward:
        assert [forward(i) for i in range(2)] == [0, 1]
    assert opened == ["forward micro=0", "forward micro=1"]
