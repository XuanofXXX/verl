"""Minimal repro for the vLLM v1 IPC routed_experts serialization bug.

verl's vLLMHttpServer builds the engine via ``AsyncLLM.from_vllm_config``
(v1, async + multiprocess EngineCore -> IPC socket + MsgpackDecoder), while
the earlier probe used ``AsyncLLMEngine`` (now an alias of AsyncLLM, but built
through ``from_engine_args``). Under verl's agent_loop load the engine-core
socket decode raises::

    msgspec.ValidationError: cannot unpack non-iterable int object - at `$[1][N][2][1]`
        (or) Expected `object | null`, got `array` - at `$[N]`

`$[1]` = EngineCoreOutputs.outputs (list), `[N]` = Nth EngineCoreOutput,
`[2]` = new_logprobs (LogprobsLists), `[1]` = logprob_token_ids (np.ndarray).
The ndarray decode does ``dtype, shape, data = arr`` and ``arr`` is an int
(an aux_buffers index from ``_encode_ndarray``), i.e. a field-misalignment
between routed_experts and the logprobs/num_nans fields on EngineCoreOutput
(``omit_defaults=True, array_like=True``).

This script mirrors verl's request shape on the SAME engine path
(AsyncLLM, enable_return_routed_experts=True) so the bug reproduces without
the rest of the trainer. Toggle LOGPROBS / ROUTED_EXPERTS to bisect.

Run:
  TP=8 .venv/bin/python examples/probe_routed_experts_mp_repro.py
  # bisect:
  LOGPROBS=0 ROUTED_EXPERTS=1 TP=8 .venv/bin/python examples/probe_routed_experts_mp_repro.py
  LOGPROBS=0 ROUTED_EXPERTS=0 TP=8 .venv/bin/python examples/probe_routed_experts_mp_repro.py
"""

import asyncio
import os
import sys
import traceback

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM  # v1, async multiprocess IPC

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507",
)
TP = int(os.environ.get("TP", "8"))
# verl-ish load: a whole rollout mini-batch fired at once.
N_PROMPTS = int(os.environ.get("N_PROMPTS", "32"))  # ppo_mini_batch_size-ish
ROLLOUT_N = int(os.environ.get("ROLLOUT_N", "8"))  # rollout.n  -> 256 in-flight
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "8192"))
# bisect knobs
USE_LOGPROBS = os.environ.get("USE_LOGPROBS", "1") == "1"  # logprobs=0 when on
USE_ROUTED_EXPERTS = os.environ.get("ROUTED_EXPERTS", "1") == "1"
USE_TOKEN_IDS = os.environ.get("USE_TOKEN_IDS", "1") == "1"  # verl passes prompt_ids

PROMPTS = [
    "Hello, how are you?",
    "Explain gradient descent in one sentence.",
    "What is the capital of France?",
    "Write a haiku about the ocean.",
    "Name three primary colors.",
    "What does DNA stand for?",
    "Translate 'good morning' to Spanish.",
    "Summarize the plot of Romeo and Juliet in two sentences.",
]


async def one_generate(engine, sp, prompt, req_id):
    final = None
    async for out in engine.generate(prompt, sp, request_id=req_id):
        final = out
    return final


async def main():
    import vllm

    print("=== vLLM v1 multiprocess IPC routed_experts repro ===", flush=True)
    print(f"vllm={vllm.__version__}  TP={TP}", flush=True)
    print(
        f"N_PROMPTS={N_PROMPTS} ROLLOUT_N={ROLLOUT_N} MAX_TOKENS={MAX_TOKENS} in_flight={N_PROMPTS * ROLLOUT_N}",
        flush=True,
    )
    print(
        f"logprobs={'0 (on)' if USE_LOGPROBS else 'None (off)'}  "
        f"routed_experts={USE_ROUTED_EXPERTS}  token_ids={USE_TOKEN_IDS}",
        flush=True,
    )

    args = AsyncEngineArgs(
        model=MODEL_PATH,
        tensor_parallel_size=TP,
        enable_return_routed_experts=USE_ROUTED_EXPERTS,
        max_model_len=4096 + MAX_TOKENS,
        gpu_memory_utilization=0.7,
        enforce_eager=True,
        dtype="bfloat16",
    )

    print("=== building AsyncLLM (v1, multiprocess IPC) ===", flush=True)
    engine = AsyncLLM.from_engine_args(args)

    # Mirror verl agent_loop sampling params exactly.
    sp = SamplingParams(
        n=1,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
        temperature=0.6,
        top_p=0.95,
        top_k=-1,
        min_p=0.0,
        stop=[],
        stop_token_ids=[],
        bad_words=[],
        include_stop_str_in_output=False,
        ignore_eos=False,
        max_tokens=MAX_TOKENS,
        min_tokens=0,
        logprobs=0 if USE_LOGPROBS else None,
        prompt_logprobs=None,
        skip_special_tokens=True,
        spaces_between_special_tokens=True,
    )

    prompts = (PROMPTS * ((N_PROMPTS + len(PROMPTS) - 1) // len(PROMPTS)))[:N_PROMPTS]

    inputs = prompts
    if USE_TOKEN_IDS:
        print("=== tokenizing prompts (verl passes prompt_ids) ===", flush=True)
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL_PATH)
        inputs = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]

    tasks = []
    for pi, inp in enumerate(inputs):
        for si in range(ROLLOUT_N):
            tasks.append(one_generate(engine, sp, inp, f"req-{pi}-{si}"))

    print(f"=== launching {len(tasks)} concurrent generate() (all at once) ===", flush=True)
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    except Exception as e:
        print(f"!! gather RAISED: {type(e).__name__}: {e}", flush=True)
        traceback.print_exc()
        await _shutdown(engine)
        sys.exit(1)

    n_ok = n_err = 0
    err_sample = None
    for r in results:
        if isinstance(r, Exception):
            n_err += 1
            if err_sample is None:
                err_sample = r
        else:
            n_ok += 1

    print(f"=== results: ok={n_ok}  err={n_err} ===", flush=True)

    if n_err > 0:
        e = err_sample
        print(f"!! first error: {type(e).__name__}: {e}", flush=True)
        traceback.print_exception(type(e), e, e.__traceback__)
        print("REPRODUCED on AsyncLLM v1 multiprocess IPC path.", flush=True)
        await _shutdown(engine)
        sys.exit(1)

    sample = next(r for r in results if not isinstance(r, Exception))
    co = sample.outputs[0]
    re_ = getattr(co, "routed_experts", "MISSING_ATTR")
    print("---- sample CompletionOutput ----", flush=True)
    print(f"text[:60]: {co.text[:60]!r}", flush=True)
    print(f"num_tokens: {len(co.token_ids)}", flush=True)
    print(f"routed_experts type: {type(re_)}", flush=True)
    if hasattr(re_, "shape"):
        print(f"routed_experts shape: {re_.shape}", flush=True)
    print("=== DONE: no error ===", flush=True)
    await _shutdown(engine)


async def _shutdown(engine):
    try:
        await engine.shutdown()
    except Exception as e:
        print(f"(engine.shutdown() -> {type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
