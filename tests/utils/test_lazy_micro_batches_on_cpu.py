# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Check lazy Megatron microbatches preserve order, gradients and VPP isolation."""

import weakref

import pytest
import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.megatron.pipeline_parallel import make_batch_generator
from verl.workers.engine.utils import prepare_micro_batches


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("group_size", [1, 2])
def test_lazy_microbatches_match_eager_values_and_gradients(monkeypatch, dynamic, group_size):
    lengths = [2, 3, 4, 1, 2, 4, 1, 3]
    batch = TensorDict(
        {
            "input_ids": torch.nested.as_nested_tensor([torch.arange(n) for n in lengths], layout=torch.jagged),
            "routed_experts": torch.nested.as_nested_tensor(
                [torch.full((n, 2, 3), i, dtype=torch.int16) for i, n in enumerate(lengths)], layout=torch.jagged
            ),
            "features": torch.arange(24, dtype=torch.float32).reshape(8, 3) / 24,
        },
        batch_size=[8],
    )
    tu.assign_non_tensor(
        batch,
        use_dynamic_bsz=dynamic,
        sp_size=1,
        force_group_size=group_size,
        max_token_len_per_gpu=8,
        micro_batch_size_per_gpu=1,
    )
    eager, eager_indices = prepare_micro_batches(batch)
    original_select = tu.index_select_tensor_dict
    selected = []

    def select(*args):
        result = original_select(*args)
        selected.append(weakref.ref(result))
        return result

    monkeypatch.setattr(tu, "index_select_tensor_dict", select)
    lazy, indices = prepare_micro_batches(batch, lazy=True)
    assert indices == eager_indices
    assert len(lazy) == len(eager)
    assert not selected  # Scheduling must not allocate tensor copies.
    for expected, actual in zip(eager, lazy, strict=True):
        for key in ("input_ids", "routed_experts"):
            torch.testing.assert_close(actual[key].values(), expected[key].values())
            torch.testing.assert_close(actual[key].offsets(), expected[key].offsets())
        torch.testing.assert_close(actual["features"], expected["features"])
    del actual
    assert all(ref() is None for ref in selected)  # No cache of consumed microbatches.

    gradients = []
    for batches in (eager, lazy):
        weight = torch.tensor([0.2, -0.5, 0.7], requires_grad=True)
        for mb in batches:
            (mb["features"] @ weight).square().sum().backward()
        gradients.append(weight.grad)
    torch.testing.assert_close(*gradients, rtol=0, atol=0)

    # VPP iterators use the same sample order but independent mutable batches.
    generators = make_batch_generator(lazy, 2, micro_batch_metadata={"num_micro_batch": len(lazy)})
    first = next(generators[0])
    second = next(generators[1])
    assert tu.get_non_tensor_data(first, "num_micro_batch", default=None) == len(lazy)
    before = second["features"].clone()
    first["features"].zero_()
    torch.testing.assert_close(second["features"], before)
    for left, right in zip(*generators, strict=True):
        torch.testing.assert_close(left["features"], right["features"])
