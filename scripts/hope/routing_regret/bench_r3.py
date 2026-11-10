# bench_r3.py

import argparse
import random
import time

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt


def build_prompts(tokenizer, batch_size, prompt_len, seed=42):
    """
    构造完全固定的 token-level prompts。
    R3 / non-R3 使用相同 seed，因此输入完全一致。
    """
    rng = random.Random(seed)

    # 避开一部分特殊 token
    special_ids = set(tokenizer.all_special_ids)
    valid_ids = [
        i for i in range(tokenizer.vocab_size)
        if i not in special_ids
    ]

    prompts = []
    for _ in range(batch_size):
        token_ids = rng.choices(valid_ids, k=prompt_len)
        prompts.append(
            TokensPrompt(prompt_token_ids=token_ids)
        )

    return prompts


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507")
    parser.add_argument("--r3", action="store_true")

    parser.add_argument("--tp", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)

    parser.add_argument("--prompt-len", type=int, default=1024)
    parser.add_argument("--output-len", type=int, default=4096)

    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)

    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)

    args = parser.parse_args()

    print("=" * 80)
    print(f"model      : {args.model}")
    print(f"R3         : {args.r3}")
    print(f"TP         : {args.tp}")
    print(f"batch      : {args.batch_size}")
    print(f"prompt len : {args.prompt_len}")
    print(f"output len : {args.output_len}")
    print("=" * 80)

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------

    load_start = time.perf_counter()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        dtype="bfloat16",

        # R3 的关键开关
        enable_return_routed_experts=args.r3,

        gpu_memory_utilization=args.gpu_memory_utilization,

        # benchmark 时关闭，避免重复 prompt 命中 prefix cache
        enable_prefix_caching=False,

        max_model_len=args.prompt_len + args.output_len + 128,

        trust_remote_code=True,
    )

    load_time = time.perf_counter() - load_start

    tokenizer = llm.get_tokenizer()

    prompts = build_prompts(
        tokenizer,
        batch_size=args.batch_size,
        prompt_len=args.prompt_len,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.output_len,
        min_tokens=args.output_len,
        ignore_eos=True,

        # 不测 tokenizer / detokenize 开销
        detokenize=False,
    )

    # ------------------------------------------------------------------
    # Warmup
    # ------------------------------------------------------------------

    print("\nWarmup...")

    for _ in range(args.warmup):
        llm.generate(
            prompts,
            sampling_params,
            use_tqdm=False,
        )

    # ------------------------------------------------------------------
    # Benchmark
    # ------------------------------------------------------------------

    latencies = []

    for i in range(args.repeat):
        start = time.perf_counter()

        outputs = llm.generate(
            prompts,
            sampling_params,
            use_tqdm=False,
        )

        elapsed = time.perf_counter() - start
        latencies.append(elapsed)

        num_output_tokens = sum(
            len(x.outputs[0].token_ids)
            for x in outputs
        )

        output_tps = num_output_tokens / elapsed

        print(
            f"[{i + 1}/{args.repeat}] "
            f"time={elapsed:.3f}s  "
            f"output_throughput={output_tps:.2f} tok/s"
        )

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    avg_time = sum(latencies) / len(latencies)

    total_output_tokens = (
        args.batch_size * args.output_len
    )

    total_input_tokens = (
        args.batch_size * args.prompt_len
    )

    output_tps = total_output_tokens / avg_time
    total_tps = (
        total_input_tokens + total_output_tokens
    ) / avg_time

    request_tps = args.batch_size / avg_time

    print("\n" + "=" * 80)
    print("RESULT")
    print("=" * 80)

    print(f"R3                  : {args.r3}")
    print(f"model load time     : {load_time:.3f} s")
    print(f"avg inference time  : {avg_time:.3f} s")
    print(f"request throughput  : {request_tps:.3f} req/s")
    print(f"output throughput   : {output_tps:.2f} tok/s")
    print(f"total throughput    : {total_tps:.2f} tok/s")

    # ------------------------------------------------------------------
    # 检查 R3 routing 输出
    # ------------------------------------------------------------------

    if args.r3:
        routed = outputs[0].outputs[0].routed_experts

        assert routed is not None, (
            "R3 enabled, but routed_experts is None"
        )

        print(f"routed_experts shape: {routed.shape}")
        print(f"routed_experts dtype: {routed.dtype}")


if __name__ == "__main__":
    main()