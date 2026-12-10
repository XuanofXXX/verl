"""Loaded only in the isolated benchmark workers, before vLLM captures graphs."""

from collections import Counter
from functools import wraps

import torch
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
from vllm.model_executor.layers.fused_moe.experts import triton_moe

calls = Counter()
shapes = Counter()
original_ar = CustomAllreduce.all_reduce
original_config = triton_moe.try_get_optimal_moe_config


@wraps(original_ar)
def observe_ar(self, inp, **kwargs):
    result = original_ar(self, inp, **kwargs)
    phase = "capture" if torch.cuda.is_current_stream_capturing() else "eager"
    calls[f"{phase}:{inp.numel() * inp.element_size()}B"] += 1
    return result


@wraps(original_config)
def observe_config(w1_shape, w2_shape, top_k, dtype, M, block_shape=None):
    config = original_config(w1_shape, w2_shape, top_k, dtype, M, block_shape)
    shapes[str(M)] += 1
    return config


CustomAllreduce.all_reduce = observe_ar
triton_moe.try_get_optimal_moe_config = observe_config


class BenchmarkProbe:
    def q35_probe(self):
        from vllm.distributed.parallel_state import get_tp_group

        comm = getattr(get_tp_group().device_communicator, "ca_comm", None)
        status = dict(
            rank=self.rank,
            custom_ready=comm is not None and not comm.disabled,
            custom_launches=dict(calls),
            moe_m=dict(shapes),
        )
        # AsyncLLM returns only the first DP engine's RPC response.
        print("Q35_PROBE", status, flush=True)
        return status
