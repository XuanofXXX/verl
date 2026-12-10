"""Single-GPU Qwen3.5 DeepEP conversion and local permutation benchmark."""

import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch

import torch
from megatron.core.config import is_experimental_enabled
from megatron.core.transformer.moe import token_dispatcher as dispatcher

from verl.utils.megatron.deepep_multihot import enable_fused_multihot


def benchmark(rows):
    # Sample distinct global top-8 routes, conditional on reaching this EP rank.
    routes = torch.rand(rows * 2, 256, device="cuda").topk(8).indices
    indices = routes.masked_fill(routes >= 32, -1)
    indices = indices[(indices >= 0).any(dim=1)][:rows].contiguous()
    assert len(indices) == rows
    probs = torch.rand(rows, 8, device="cuda", requires_grad=True)
    counts = indices[indices >= 0].bincount(minlength=32).cpu()
    hidden = torch.randn(rows, 2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad_map = torch.randn(rows, 32, device="cuda")
    grad_probs = torch.randn(int(counts.sum()), device="cuda")
    grad_hidden = torch.randn(len(grad_probs), 2048, device="cuda", dtype=hidden.dtype)

    # Start immediately after network dispatch. No process group or DeepEP buffer is needed.
    manager = object.__new__(dispatcher._DeepepManager)
    manager.config = SimpleNamespace(
        moe_router_padding_for_quantization=False, use_transformer_engine_op_fuser=False, fp8=None, fp4=None
    )
    manager.router_dtype = "fp32"
    manager.num_local_experts = 32
    manager.permute_fusion = True
    print(f"rows={rows} assignments={len(grad_probs)}", flush=True)

    layer = torch.nn.Module()
    layer.token_dispatcher = SimpleNamespace(_comm_manager=manager)
    original = manager._indices_to_multihot
    assert enable_fused_multihot([layer]) == 1
    fused_converter = manager._indices_to_multihot

    def select(enabled):
        manager._indices_to_multihot = fused_converter if enabled else original

    def convert():
        return manager._indices_to_multihot(indices, probs)

    def permute():
        manager.dispatched_indices = indices
        manager.dispatched_probs = probs
        manager.tokens_per_expert = counts
        return manager.get_permuted_hidden_states_by_experts(hidden)

    measure(select, "convert", convert, (probs,), (None, grad_map))
    measure(select, "convert+permute", permute, (hidden, probs), (grad_hidden, grad_probs))


def measure(select, name, forward, inputs, grads):
    def run():
        outputs = forward()
        pairs = [(out, grad) for out, grad in zip(outputs, grads, strict=True) if grad is not None]
        active, upstream = zip(*pairs, strict=True)
        return (*outputs, *torch.autograd.grad(active, inputs, upstream))

    with patch.object(dispatcher, "fused_indices_to_multihot", wraps=dispatcher.fused_indices_to_multihot) as fused:
        select(False)
        reference = run()
        assert fused.call_count == 0
        select(True)
        actual = run()
        assert fused.call_count == 1
        for a, b in zip(actual, reference, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        del actual, reference

    for backward, fn in ((False, forward), (True, run)):
        samples = {False: [], True: []}
        for enabled in samples:
            select(enabled)
            for _ in range(10):
                fn()
        for trial in range(10):
            for enabled in (False, True) if trial % 2 == 0 else (True, False):
                select(enabled)
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(30):
                    fn()
                torch.cuda.synchronize()
                samples[enabled].append((time.perf_counter() - start) * 1e6 / 30)
        base, fast = map(statistics.median, samples.values())
        print(
            f"{name} backward={backward} exact=True base_us={base:.2f} fused_us={fast:.2f} speedup={base / fast:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    torch.manual_seed(42)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    assert not is_experimental_enabled()
    for size in (16384, 49152, 65536):
        benchmark(size)
    assert not is_experimental_enabled()
