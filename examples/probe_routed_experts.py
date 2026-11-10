"""Minimal repro: does vLLM's enable_return_routed_experts work on Qwen3-30B-A3B?

Run:
  .venv/bin/python examples/probe_routed_experts.py
"""

import os
import sys

from vllm import LLM, SamplingParams

MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507",
)
TP = int(os.environ.get("TP", "8"))


def main():
    print("vllm enable_return_routed_experts probe", flush=True)
    print(f"model: {MODEL_PATH}", flush=True)
    print(f"TP={TP}", flush=True)

    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=TP,
        enable_return_routed_experts=True,
        max_model_len=4096,
        gpu_memory_utilization=0.7,
        enforce_eager=True,
        dtype="bfloat16",
    )

    sp = SamplingParams(temperature=0.0, max_tokens=16)
    prompts = ["Hello, how are you?"]

    print("=== generating ===", flush=True)
    try:
        outputs = llm.generate(prompts, sp)
    except Exception as e:
        print(f"!! generate() RAISED: {type(e).__name__}: {e}", flush=True)
        import traceback

        traceback.print_exc()
        sys.exit(1)

    for out in outputs:
        for co in out.outputs:
            print("---- CompletionOutput ----", flush=True)
            print(f"text: {co.text!r}", flush=True)
            print(f"token_ids[:8]: {co.token_ids[:8]}", flush=True)
            re_ = getattr(co, "routed_experts", "MISSING_ATTR")
            print(f"routed_experts type: {type(re_)}", flush=True)
            print(f"routed_experts repr (truncated): {repr(re_)[:500]}", flush=True)
            if hasattr(re_, "__len__"):
                try:
                    print(f"routed_experts len: {len(re_)}", flush=True)
                except Exception as e:
                    print(f"len() failed: {e}", flush=True)
            if isinstance(re_, dict):
                print(f"routed_experts keys: {list(re_.keys())[:10]}", flush=True)
            elif isinstance(re_, (list, tuple)) and re_:
                print(f"first elem type: {type(re_[0])}", flush=True)
                print(f"first elem repr: {repr(re_[0])[:300]}", flush=True)

    print("=== DONE (no serialization error on sync LLM path) ===", flush=True)


if __name__ == "__main__":
    main()
