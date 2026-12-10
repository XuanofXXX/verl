# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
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

from collections import Counter

import pytest
import torch

from verl.trainer.ppo.v1.math_curriculum import MathCurriculum


def _rows(n):
    return [{"raw_prompt": [{"role": "user", "content": str(i)}], "index": i} for i in range(n)]


def test_ranked_pass_then_shuffled_thinning_and_resume(tmp_path):
    rows = _rows(40)
    loader = MathCurriculum(rows, n=16, seed=19)
    outcomes = [
        ([1] * 16, [1] * 16),
        ([1] * 15 + [0.75], [1] * 16),
        ([1, -1] * 8, [1, 0] * 8),
        ([-1] * 16, [0] * 16),
    ]
    for i in range(40):
        batch = next(loader)
        assert batch["index"][0] == i
        loader.observe(batch["uid"][0], *outcomes[i % 4])
    metrics = loader.step_metrics()
    for category in loader.keep:
        assert metrics["training/curriculum/pool_" + category] == 10
    assert metrics["training/curriculum/variable_reward_fraction"] == 0.5

    pending = next(loader)["uid"][0]
    torch.save(loader.state_dict(), tmp_path / "data.pt")
    resumed = MathCurriculum(rows, n=16, seed=999)
    resumed.load_state_dict(torch.load(tmp_path / "data.pt", weights_only=False))
    for stream in (loader, resumed):
        stream.observe(pending, *outcomes[2])
    indices = [next(loader)["index"][0] for _ in range(1800)]
    assert indices == [next(resumed)["index"][0] for _ in indices]
    counts = Counter(i % 4 for i in indices)
    assert counts[0] == 0
    assert counts[2] > counts[1] > counts[3] > 0
    assert indices[:10] != sorted(indices[:10])


def test_duplicate_identity_late_feedback_and_exhaustion():
    row = _rows(1)[0]
    loader = MathCurriculum([row, row, dict(row, reward_model={"ground_truth": "other"})], n=2, seed=0)
    older, newer = [next(loader)["uid"][0] for _ in range(2)]
    loader.observe(newer, [1, 1], [1, 1])
    loader.observe(older, [1, -1], [1, 0])
    other = next(loader)["uid"][0]
    with pytest.raises(ValueError, match="binary acc"):
        loader.observe(other, [1, 1], [1, None])
    loader.observe(other, [1, 1], [1, 1])
    with pytest.raises(RuntimeError, match="paused"):
        next(loader)
    assert loader.step_metrics()["training/curriculum/pool_paused"] == 2


def test_reject_static_checkpoint_and_invalid_rates():
    with pytest.raises(ValueError, match="matching curriculum"):
        MathCurriculum(_rows(1), 2, 1).load_state_dict({})
    with pytest.raises(ValueError, match="probabilities"):
        MathCurriculum(_rows(1), 2, 1, wrong_keep=0)
