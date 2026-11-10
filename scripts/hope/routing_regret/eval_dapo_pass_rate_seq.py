#!/usr/bin/env python3
"""DAPO-17k 逐题 pass-rate 评测（序贯早停版）。

对每道题逐次采样（n=1），一旦出现一次失败即判定「非 8/8 全对」并停止该题。
- 8/8 全对（太简单，GRPO 零梯度）的判定是精确的
- 非全对题记录「首次失败前的连续成功数」（pass rate 下界，censored）
这样难题只需 1-2 roll，只有疑似简单的题才需要跑满 8 roll，总工作量 ~1/3。

配置（与训练 rollout 一致，除注明外）:
  - Qwen3-30B-A3B-Instruct-2507, temperature=1.0, top_p=1.0, top_k=-1
  - token 预算默认 4096（训练为 8192；4096 下 8/8 ⊆ 8192 下 8/8，过滤方向保守安全）
  - 打分: verl math_dapo.compute_score
  - fp8 KV cache 提速（对采样结果影响远小于采样噪声）

输出: results_seq.jsonl 每题一行:
  {index, q_index, rolls, n_correct, censored, pass_rate_lb, resp_snippets, resp_lens, finish_reasons}
"""

import argparse
import hashlib
import json
import os
import sys
import time

import pyarrow.parquet as pq

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO_ROOT)

# 不要在顶层 import verl（父进程 CUDA 初始化会破坏 vLLM fork/spawn worker），引擎启动后再加载

MODEL_PATH = (
    "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/"
    "hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507"
)

TEMPERATURE = 1.0
TOP_P = 1.0
TOP_K = -1
MAX_PROMPT_LEN = 2048


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default=MODEL_PATH)
    p.add_argument("--n-rolls", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--chunk", type=int, default=8192, help="每次 generate 的 prompt 数")
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-mem", type=float, default=0.93)
    p.add_argument("--max-num-seqs", type=int, default=512)
    p.add_argument("--kv-cache-dtype", default="fp8")
    p.add_argument("--seed-base", type=int, default=1_000_000, help="每请求 seed = base + idx*16 + round")
    p.add_argument("--save-resp-sample", type=int, default=16)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    results_path = os.path.join(args.out_dir, "results_seq.jsonl")

    table = pq.read_table(args.data)
    rows = table.to_pylist()
    n_q = len(rows)
    print(f"[seq] total questions: {n_q}", flush=True)

    # 断点续跑
    done = {}  # index -> record
    if os.path.exists(results_path):
        with open(results_path) as f:
            for line in f:
                r = json.loads(line)
                done[r["index"]] = r
        print(f"[seq] resume: {len(done)} finalized", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = [tokenizer.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False) for r in rows]

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=MAX_PROMPT_LEN + args.max_tokens,
        gpu_memory_utilization=args.gpu_mem,
        enable_prefix_caching=True,
        max_num_seqs=args.max_num_seqs,
        kv_cache_dtype=args.kv_cache_dtype,
        seed=0,
        trust_remote_code=True,
    )
    from verl.utils.reward_score import math_dapo

    t0 = time.time()
    total_tokens = 0
    with open(results_path, "a") as fout:
        for rnd in range(1, args.n_rolls + 1):  # roll 序号
            # 本轮仍存活的题：未 finalize = 此前 (rnd-1) 次全对
            alive = [i for i in range(n_q) if i not in done]
            if not alive:
                break
            t_round = time.time()
            round_tokens = 0
            round_fail = 0
            round_pass8 = 0
            for c0 in range(0, len(alive), args.chunk):
                batch = alive[c0 : c0 + args.chunk]
                sps = [
                    SamplingParams(
                        n=1,
                        temperature=TEMPERATURE,
                        top_p=TOP_P,
                        top_k=TOP_K,
                        max_tokens=args.max_tokens,
                        seed=args.seed_base + i * 16 + rnd,
                    )
                    for i in batch
                ]
                outs = llm.generate([prompts[i] for i in batch], sps, use_tqdm=False)
                finalized_now = []
                for i, out in zip(batch, outs):
                    o = out.outputs[0]
                    resp = o.text
                    gt = rows[i]["reward_model"]["ground_truth"]
                    score = math_dapo.compute_score(resp, gt)
                    round_tokens += len(o.token_ids)
                    if i < args.save_resp_sample and rnd <= 2:
                        with open(os.path.join(args.out_dir, f"resp_sample_{i}_r{rnd}.txt"), "w") as fs:
                            fs.write(resp)
                    snippet = hashlib.md5(resp[-200:].encode()).hexdigest()[:8]
                    if score["acc"]:
                        if rnd == args.n_rolls:
                            rec = {
                                "index": i,
                                "q_index": rows[i]["extra_info"]["index"],
                                "rolls": rnd,
                                "n_correct": rnd,
                                "censored": False,
                                "pass_rate_lb": 1.0,
                                "budget": args.max_tokens,
                                "resp_md5": [snippet],
                                "resp_lens": [len(o.token_ids)],
                                "finish_reasons": [o.finish_reason],
                            }
                            done[i] = rec
                            finalized_now.append(rec)
                            round_pass8 += 1
                        # else: 存活，下一轮继续
                    else:
                        rec = {
                            "index": i,
                            "q_index": rows[i]["extra_info"]["index"],
                            "rolls": rnd,
                            "n_correct": rnd - 1,
                            "censored": True,
                            "pass_rate_lb": (rnd - 1) / args.n_rolls,
                            "budget": args.max_tokens,
                            "resp_md5": [snippet],
                            "resp_lens": [len(o.token_ids)],
                            "finish_reasons": [o.finish_reason],
                        }
                        done[i] = rec
                        finalized_now.append(rec)
                        round_fail += 1
                for rec in finalized_now:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            total_tokens += round_tokens
            dt = time.time() - t_round
            print(
                f"[seq] round {rnd}/{args.n_rolls} | alive-in: {len(alive)} | "
                f"fail: {round_fail} | 8of8: {round_pass8} | {round_tokens/dt:.0f} tok/s | "
                f"done {len(done)}/{n_q} | total {total_tokens/1e6:.0f}M tok | "
                f"elapsed {(time.time()-t0)/3600:.2f}h",
                flush=True,
            )

    print(f"[seq] ALL DONE in {(time.time()-t0)/3600:.2f}h -> {results_path}", flush=True)


if __name__ == "__main__":
    main()
