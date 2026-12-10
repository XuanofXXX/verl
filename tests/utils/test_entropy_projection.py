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

import pytest
import torch

from verl.utils.kernel.linear_cross_entropy import linear_cross_entropy


@pytest.mark.parametrize(
    "capability,expected", [((8, 0), (64, 128, 4)), ((8, 6), (128, 256, 8)), ((9, 0), (128, 256, 8))]
)
def test_entropy_projection_config(monkeypatch, capability, expected):
    pytest.importorskip("triton")
    from verl.utils.kernel import kernels

    monkeypatch.setattr(kernels, "is_cuda_available", True)
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    monkeypatch.setattr(kernels, "get_device_capability", lambda: capability)
    for backward in (False, True):
        config = kernels._entropy_projection_config(split_backward=backward)
        assert (config.kwargs["BLOCK_SIZE_M"], config.kwargs["BLOCK_SIZE_N"], config.num_warps) == expected
        assert config.kwargs["BLOCK_SIZE_K"] == 32
        assert config.kwargs.get("GROUP_SIZE_M") == (16 if backward else None)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("use_entropy", [False, True])
def test_projection_gradients_across_split_and_partial_tiles(use_entropy):
    # Cross both a 9504-column backward split and partial token/vocabulary tiles.
    generator = torch.Generator(device="cuda").manual_seed(42)
    hidden = torch.randn(71, 128, device="cuda", generator=generator).bfloat16().requires_grad_()
    weight = (torch.randn(9665, 128, device="cuda", generator=generator) * 0.05).bfloat16().requires_grad_()
    labels = torch.randint(len(weight), (len(hidden),), device="cuda", generator=generator)
    labels[:5] = torch.tensor([0, 127, 9503, 9504, 9664], device="cuda")
    temperature = 0.9
    logp, entropy = linear_cross_entropy(hidden, weight, labels, temperature, "none", None)
    log_dist = torch.log_softmax(hidden.float() @ weight.float().T / temperature, dim=-1)
    ref_logp = log_dist.gather(1, labels[:, None]).squeeze(1)
    ref_entropy = -(log_dist.exp() * log_dist).sum(-1)
    for actual, expected in ((logp, ref_logp), (entropy, ref_entropy)):
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    grad = torch.randn(len(hidden), device="cuda", generator=generator)
    loss = logp + 0.2 * entropy if use_entropy else logp
    reference = ref_logp + 0.2 * ref_entropy if use_entropy else ref_logp
    actual_grads = torch.autograd.grad(loss, (hidden, weight), grad)
    ref_grads = torch.autograd.grad(reference, (hidden, weight), grad)
    for actual, expected in zip(actual_grads, ref_grads, strict=True):
        # The split backward rounds partial products to BF16 before accumulation.
        assert (actual.float() - expected.float()).norm() < 0.01 * expected.float().norm()
