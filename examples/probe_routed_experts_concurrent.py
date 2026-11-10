"""Concurrent repro: mirror verl's rollout request shape.

verl's vLLMHttpServer fires n=8 parallel generate() calls per prompt and
many prompts at once, with sampling params close to val_kwargs
(temperature=0.6, top_p=0.95, max_tokens=8192, logprobs=0, prompt_logprobs=0).
The single-request probe (probe_routed_experts_async.py) returned routed_experts
fine, so this script widens the gap: many concurrent requests with the verl-like
sampling params, to see if batched EngineCoreOutputs + routed_experts breaks the
async socket decode path under concurrency.

Run:
  TP=8 .venv/bin/python examples/probe_routed_experts_concurrent.py
  # tune load:
  N_PROMPTS=8 ROLLOUT_N=8 MAX_TOKENS=8192 TP=8 .venv/bin/python examples/probe_routed_experts_concurrent.py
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
N_PROMPTS = int(os.environ.get("N_PROMPTS", "64"))  # distinct prompts (verl ppo_mini_batch_size)
ROLLOUT_N = int(os.environ.get("ROLLOUT_N", "8"))  # n per prompt (verl rollout.n) -> 512 total
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "8192"))  # verl max_response_length
USE_LOGPROBS = os.environ.get("USE_LOGPROBS", "1") == "1"
USE_TOKEN_IDS = os.environ.get("USE_TOKEN_IDS", "1") == "1"  # verl passes prompt_ids, not raw text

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


def _build_tokenizer(model_path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path)


async def main():
    import vllm

    print("vllm concurrent routed_experts probe", flush=True)
    print(f"vllm={vllm.__version__}  TP={TP}", flush=True)
    print(
        f"N_PROMPTS={N_PROMPTS}  ROLLOUT_N={ROLLOUT_N}  "
        f"MAX_TOKENS={MAX_TOKENS}  logprobs={'on' if USE_LOGPROBS else 'off'}",
        flush=True,
    )
    print(f"total concurrent requests = {N_PROMPTS * ROLLOUT_N}", flush=True)

    args = AsyncEngineArgs(
        model=MODEL_PATH,
        tensor_parallel_size=TP,
        enable_return_routed_experts=True,
        max_model_len=4096 + MAX_TOKENS,
        gpu_memory_utilization=0.7,
        enforce_eager=True,
        dtype="bfloat16",
    )

    print("=== building AsyncLLMEngine ===", flush=True)
    engine = AsyncLLMEngine.from_engine_args(args)

    # Match verl's actual sampling_params exactly (from the user's print):
    #   logprobs=0, prompt_logprobs=None, repetition_penalty=1.0, stop=[], ...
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

    # verl passes prompt_ids (token ids) to vLLM, not raw text. Mirror that.
    inputs = prompts
    if USE_TOKEN_IDS:
        print("=== tokenizing prompts (verl passes prompt_ids) ===", flush=True)
        tok = _build_tokenizer(MODEL_PATH)
        inputs = [tok(p, add_special_tokens=False)["input_ids"] for p in prompts]

    tasks = []
    for pi, inp in enumerate(inputs):
        for si in range(ROLLOUT_N):
            tasks.append(one_generate(engine, sp, inp, f"req-{pi}-{si}"))

    print(f"=== launching {len(tasks)} concurrent generate() calls ===", flush=True)
    try:
        results = await asyncio.gather(*tasks, return_exceptions=True)
    except Exception as e:
        print(f"!! gather RAISED: {type(e).__name__}: {e}", flush=True)
        import traceback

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
        import traceback

        traceback.print_exception(type(e), e, e.__traceback__)
        print("REPRODUCED under concurrency.", flush=True)
        await _shutdown(engine)
        sys.exit(1)

    # inspect one good result
    sample = next(r for r in results if not isinstance(r, Exception))
    co = sample.outputs[0]
    re_ = getattr(co, "routed_experts", "MISSING_ATTR")
    print("---- sample CompletionOutput ----", flush=True)
    print(f"text[:60]: {co.text[:60]!r}", flush=True)
    print(f"num_tokens: {len(co.token_ids)}", flush=True)
    print(f"routed_experts type: {type(re_)}", flush=True)
    if hasattr(re_, "shape"):
        print(f"routed_experts shape: {re_.shape}", flush=True)

    print("=== DONE: all concurrent requests returned routed_experts without error ===", flush=True)
    await _shutdown(engine)


async def _shutdown(engine):
    try:
        await engine.shutdown()
    except Exception as e:
        print(f"(engine.shutdown() -> {type(e).__name__}: {e})", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
