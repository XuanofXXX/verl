"""Async repro: does routed_experts survive the EngineCore -> client ZMQ socket?

verl runs the rollout engine as a Ray actor wrapping AsyncLLMEngine. AsyncLLM
always puts EngineCore in a subprocess (EngineCoreClient.make_async_mp_client),
so outputs cross a ZMQ socket as msgspec/msgpack frames. A bare numpy.ndarray
in routed_experts can break that decode path even though the in-process sync
LLM path works fine (see probe_routed_experts.py).

If generate() raises ValidationError / "Extension type code 0" /
"cannot unpack non-iterable int", we've reproduced the verl failure inside
vLLM alone, independent of verl.

Run:
  TP=8 .venv/bin/python examples/probe_routed_experts_async.py
"""

import asyncio
import os
import sys

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507",
)
TP = int(os.environ.get("TP", "8"))


async def main():
    print("vllm async routed_experts probe", flush=True)
    print(f"model: {MODEL_PATH}", flush=True)
    print(f"TP={TP}", flush=True)
    print("vllm: ", end="", flush=True)
    import vllm

    print(vllm.__version__, flush=True)

    args = AsyncEngineArgs(
        model=MODEL_PATH,
        tensor_parallel_size=TP,
        enable_return_routed_experts=True,
        max_model_len=4096,
        gpu_memory_utilization=0.7,
        enforce_eager=True,
        dtype="bfloat16",
    )

    print("=== building AsyncLLMEngine (EngineCore runs in a subprocess) ===", flush=True)
    engine = AsyncLLMEngine.from_engine_args(args)

    sp = SamplingParams(temperature=0.0, max_tokens=16)
    prompt = "Hello, how are you?"
    req_id = "probe-0"

    print("=== generating (await stream) ===", flush=True)
    final = None
    try:
        async for out in engine.generate(prompt, sp, request_id=req_id):
            final = out
    except Exception as e:
        print(f"!! async generate RAISED: {type(e).__name__}: {e}", flush=True)
        import traceback

        traceback.print_exc()
        print("REPRODUCED: routed_experts breaks the async socket decode path.", flush=True)
        await _shutdown(engine)
        sys.exit(1)

    if final is None or not final.outputs:
        print(f"!! no output produced (final={final})", flush=True)
        await _shutdown(engine)
        sys.exit(1)

    co = final.outputs[0]
    re_ = getattr(co, "routed_experts", "MISSING_ATTR")
    print("---- CompletionOutput ----", flush=True)
    print(f"text: {co.text!r}", flush=True)
    print(f"token_ids[:8]: {co.token_ids[:8]}", flush=True)
    print(f"routed_experts type: {type(re_)}", flush=True)
    print(f"routed_experts repr (truncated): {repr(re_)[:500]}", flush=True)
    if hasattr(re_, "shape"):
        print(f"routed_experts shape: {re_.shape}", flush=True)
    if hasattr(re_, "__len__"):
        try:
            print(f"routed_experts len: {len(re_)}", flush=True)
        except Exception as e:
            print(f"len() failed: {e}", flush=True)

    print("=== DONE: async path returned routed_experts without error ===", flush=True)
    await _shutdown(engine)


async def _shutdown(engine):
    try:
        await engine.shutdown()
    except Exception as e:
        print(f"(engine.shutdown() -> {type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
