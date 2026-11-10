#!/usr/bin/env python3
"""Demo: vLLM 的 routed_experts 捕获机制（R3 bug 根因演示）。

用 vLLM 的单进程 `LLM` API（走 InprocClient，无 ZMQ IPC，routed_experts
作为 live ndarray 返回）演示一个事实：

    vLLM 捕获的 routed_experts 比 (prompt + response) 少 1 个 token。

原因：vLLM 每生成 1 个 token，捕获的是【这次 forward 的输入位置】的
expert routing。
  - decode 第 t 步：输入 = 第 t-1 个 token → 捕获位置 t-1 的 routing
    → LM head 出 logits → 采样出第 t 个 token。
  - 最后一步：输入 = 第 T-1 个 token → 捕获位置 T-1 的 routing →
    采样出第 T 个 token（最终 token）。
  - 第 T 个 token 从没当过 forward 输入 → 它的 routing 没被捕获。

所以 routed_experts 的 seq_len = prompt_len + response_len - 1。
R3 replay 时若不补这个 token，每 sample 会少 1 行，打包后逐 sample 边界
错位 1，累积导致 actor 前向 log-prob 全错位（pearson 0.34 / ppl 32x）。

跑法:
    python demo_r3_capture.py --model Qwen/Qwen1.5-MoE-A2.7B
    # 或换成出 bug 的模型（需多卡 TP）:
    python demo_r3_capture.py --model /path/to/Qwen3-30B-A3B-Instruct-2507 --tp 8
"""

import argparse

from vllm import LLM, SamplingParams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen1.5-MoE-A2.7B",
        help="任意 vLLM 支持的 MoE 模型。默认用一个小的 MoE 便于单卡跑。",
    )
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--prompt", default="The capital of France is")
    args = ap.parse_args()

    llm = LLM(
        model=args.model,
        # 关键：开启 expert routing 捕获（vLLM >= 0.22.0）。
        enable_return_routed_experts=True,
        enforce_eager=True,  # demo 用，避免 cuda graph 干扰捕获
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)  # greedy，确定性

    reqs = llm.generate([args.prompt], sp)
    req = reqs[0]
    out = req.outputs[0]
    rte = out.routed_experts  # np.ndarray [seq_len, layer_num, topk] or None

    if rte is None:
        print("routed_experts is None —— 模型可能不是 fused_moe MoE，换一个 MoE 模型。")
        return

    prompt_len = len(req.prompt_token_ids) if req.prompt_token_ids else len(llm.get_tokenizer().encode(args.prompt))
    resp_len = len(out.token_ids)
    input_len = prompt_len + resp_len  # verl actor 前向的 input_ids 长度
    rte_len = rte.shape[0]  # vLLM 捕获的 routing 行数

    print("=" * 64)
    print(f"prompt_token_ids 长度      : {prompt_len}")
    print(f"response token_ids 长度    : {resp_len}")
    print(f"input_ids 总长度 (p + r)   : {input_len}")
    print(f"routed_experts.shape       : {rte.shape}   (seq_len, layer_num, topk)")
    print(f"routed_experts seq_len     : {rte_len}")
    print(f"gap = input_len - rte_len  : {input_len - rte_len}")
    print("-" * 64)
    print(f"routed_experts dtype       : {rte.dtype}")
    print(f"routed_experts id 范围      : [{int(rte.min())}, {int(rte.max())}]   (应是全局 expert id 0..num_experts-1)")
    print("=" * 64)

    gap = input_len - rte_len
    if gap == 1:
        print("\n[确认] gap = 1：最后生成的 1 个 token 没被捕获 routing。")
        print("       这就是 R3 bug 的根因：replay 时每 sample 少 1 行 →")
        print("       逐 sample 边界错位 1 → actor 前向 log-prob 全错位。")
    elif gap == 0:
        print("\n[意外] gap = 0：这次最后 token 恰好也被捕获了（可能 finish_reason")
        print("       是 length 而非 stop，或该 token 走了某条特殊路径）。")
        print("       多跑几次 / 换 prompt，通常会出现 gap=1。")
    else:
        print(f"\n[注意] gap = {gap}，不是 1。检查模型是否 MoE / 是否开了 chunked prefill。")


if __name__ == "__main__":
    main()
