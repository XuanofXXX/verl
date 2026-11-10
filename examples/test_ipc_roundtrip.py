"""No-GPU round-trip v3: target scheduler_stats (@dataclass) + real uint8 3D routed_experts.

New dimensions vs v2:
  - SchedulerStats is a @dataclass (NOT msgspec.Struct). First error was
    `Expected object|null got array at $[2]` = scheduler_stats. We never
    set it before.
  - Real routed_experts: uint8, shape (N, 48, 8), ~3MB -> aux_buffers path.
  - vllm reports 0.24.0 (not 0.22).

    .venv/bin/python examples/test_ipc_roundtrip.py
"""

import sys

import numpy as np
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.outputs import LogprobsLists
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


def rt(obj):
    frames = MsgpackEncoder().encode(obj)
    return MsgpackDecoder(EngineCoreOutputs).decode(frames)


def case(label, obj):
    try:
        rt(obj)
        print(f"OK   {label}")
        return True
    except Exception as e:
        print(f"FAIL {label}: {type(e).__name__}: {e}")
        return False


def real_routed(n_tokens=8192, layers=48, topk=8):
    return np.zeros((n_tokens, layers, topk), dtype=np.uint8)


def real_logprobs(n_tokens=1, n_lp=1):
    return LogprobsLists(
        np.zeros((n_tokens, n_lp + 1), dtype=np.int32),
        np.zeros((n_tokens, n_lp + 1), dtype=np.float32),
        np.zeros((n_tokens,), dtype=np.int32),
    )


def main():
    import vllm

    print(f"vllm={vllm.__version__}")
    results = []

    # 1) scheduler_stats alone (@dataclass)
    results.append(case("scheduler_stats only (@dataclass)", EngineCoreOutputs(scheduler_stats=SchedulerStats())))

    # 2) scheduler_stats + outputs
    results.append(
        case(
            "scheduler_stats + 1 output",
            EngineCoreOutputs(
                scheduler_stats=SchedulerStats(num_running_reqs=4),
                outputs=[EngineCoreOutput(request_id="r0", new_token_ids=[1])],
            ),
        )
    )

    # 3) real uint8 3D routed_experts (large, aux path)
    results.append(
        case(
            "real uint8 (8192,48,8) routed_experts",
            EngineCoreOutputs(
                outputs=[EngineCoreOutput(request_id="r0", new_token_ids=[1], routed_experts=real_routed())]
            ),
        )
    )

    # 4) routed_experts + logprobs + finish (finished request)
    from vllm.v1.engine import FinishReason

    results.append(
        case(
            "routed + logprobs + finish_reason",
            EngineCoreOutputs(
                outputs=[
                    EngineCoreOutput(
                        request_id="r0",
                        new_token_ids=[1],
                        new_logprobs=real_logprobs(),
                        routed_experts=real_routed(64),
                        finish_reason=FinishReason.STOP,
                    )
                ]
            ),
        )
    )

    # 5) THE COMBO: scheduler_stats + many outputs with routed+logprobs (real verl)
    from vllm.v1.engine import FinishReason

    outs = []
    for i in range(150):
        kw = dict(request_id=f"r{i}", new_token_ids=[i], new_logprobs=real_logprobs())
        if i % 2 == 0:
            kw["routed_experts"] = real_routed(64)
            kw["finish_reason"] = FinishReason.STOP
        outs.append(EngineCoreOutput(**kw))
    results.append(
        case(
            "scheduler_stats + 150 mixed outputs (routed+lp)",
            EngineCoreOutputs(scheduler_stats=SchedulerStats(num_running_reqs=128), outputs=outs),
        )
    )

    # 6) same but NO scheduler_stats
    results.append(case("150 mixed outputs, NO scheduler_stats", EngineCoreOutputs(outputs=outs)))

    print()
    print("REPRODUCED" if not all(results) else "no failure")
    sys.exit(1 if not all(results) else 0)


if __name__ == "__main__":
    main()
