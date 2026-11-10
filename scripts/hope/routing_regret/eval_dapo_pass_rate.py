#!/usr/bin/env python3
"""对 DAPO-17k 训练集逐题评测 pass rate，用于过滤太简单的题目。

复刻训练配置（qwen3_30a3b_grpo_cxz.sh + qwen3_30a3b_template.sh 默认值）：
  - 模型: Qwen3-30B-A3B-Instruct-2507（初始 policy）
  - 采样: temperature=1.0, top_p=1.0, top_k=-1（rollout 默认值），n=8（ROLLOUT_N=8）
  - 长度: max_tokens=8192（MAX_RESPONSE_LENGTH），prompt 上限 2048
  - prompt 渲染: tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
    （ENABLE_THINKING 未设置，无额外 override）
  - 打分: verl.utils.reward_score.math_dapo.compute_score（与训练同款）

用法:
  python eval_dapo_pass_rate.py \
      --data /path/dapo-17k.parquet \
      --out-dir /path/out \
      [--limit 32] [--chunk 512] [--gpus 2,3]

输出（out_dir 下）:
  - results.jsonl      # 每题一行：index, n_correct, pass_rate, preds, resp_lens（增量写，可断点续跑）
  - (最终由 filter_dapo_by_pass_rate.py 汇总生成 parquet / 报告)
"""

import argparse
import json
import os
import sys
import time

import pyarrow.parquet as pq

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, REPO_ROOT)

# 注意：不要在模块顶层 import verl —— verl/__init__ 会在父进程初始化 CUDA，
# 导致 vLLM fork worker 报 "Cannot re-initialize CUDA in forked subprocess"。
# 打分模块在引擎启动后再懒加载。

MODEL_PATH = (
    "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/"
    "hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507"
)

N_ROLLS = 8
TEMPERATURE = 1.0
TOP_P = 1.0
TOP_K = -1
MAX_TOKENS = 8192
MAX_PROMPT_LEN = 2048


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default=MODEL_PATH)
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 题（smoke test 用），0 = 全量")
    p.add_argument("--chunk", type=int, default=512, help="每批 prompt 数（×8 序列）")
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--gpu-mem", type=float, default=0.92)
    p.add_argument("--max-model-len", type=int, default=0, help="0 = MAX_PROMPT_LEN + max_tokens")
    p.add_argument("--max-tokens", type=int, default=MAX_TOKENS)
    p.add_argument("--max-num-seqs", type=int, default=512, help="并发上限，保持在 cudagraph capture 范围内")
    p.add_argument("--kv-cache-dtype", default="auto", help="fp8 可显著加速长序列 decode")
    p.add_argument("--save-resp-sample", type=int, default=16, help="前 N 题额外存一条响应原文用于人工检查")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.max_model_len:
        args.max_model_len = MAX_PROMPT_LEN + args.max_tokens
    os.makedirs(args.out_dir, exist_ok=True)
    results_path = os.path.join(args.out_dir, "results.jsonl")

    table = pq.read_table(args.data)
    rows = table.to_pylist()
    if args.limit:
        rows = rows[: args.limit]
    print(f"[eval] total questions: {len(rows)}", flush=True)

    # 断点续跑：读已完成 index
    done = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            for line in f:
                r = json.loads(line)
                done[r["index"]] = r
        print(f"[eval] resume: {len(done)} already done", flush=True)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    # 渲染 prompt（与 rl_dataset.py 的 tokenizer.apply_chat_template 一致）
    prompts = []
    overlong = 0
    for i, row in enumerate(rows):
        text = tokenizer.apply_chat_template(row["prompt"], add_generation_prompt=True, tokenize=False)
        n_tok = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if n_tok > MAX_PROMPT_LEN:
            overlong += 1
        prompts.append(text)
    if overlong:
        print(f"[eval] WARNING: {overlong} prompts > {MAX_PROMPT_LEN} tokens（训练时会被过滤掉）", flush=True)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem,
        enable_prefix_caching=True,
        max_num_seqs=args.max_num_seqs,
        kv_cache_dtype=args.kv_cache_dtype,
        seed=0,
        trust_remote_code=True,
    )
    # 引擎已启动，现在才能安全 import verl（会初始化父进程 CUDA）
    from verl.utils.reward_score import math_dapo

    sp = SamplingParams(
        n=N_ROLLS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        max_tokens=args.max_tokens,
    )

    t0 = time.time()
    done_at_start = len(done)
    with open(results_path, "a") as fout:
        for c0 in range(0, len(rows), args.chunk):
            chunk_rows = rows[c0 : c0 + args.chunk]
            chunk_idx = list(range(c0, c0 + len(chunk_rows)))
            todo = [i for i in chunk_idx if i not in done]
            if not todo:
                continue
            t_chunk = time.time()
            outs = llm.generate([prompts[i] for i in todo], sp, use_tqdm=False)
            for i, out in zip(todo, outs):
                row = rows[i]
                gt = row["reward_model"]["ground_truth"]
                preds, corrects, lens = [], [], []
                for j, o in enumerate(out.outputs):
                    resp = o.text
                    if i < args.save_resp_sample and j == 0:
                        with open(os.path.join(args.out_dir, f"resp_sample_{i}.txt"), "w") as fs:
                            fs.write(resp)
                    score = math_dapo.compute_score(resp, gt)
                    corrects.append(int(score["acc"]))
                    preds.append(score["pred"])
                    lens.append(len(o.token_ids))
                rec = {
                    "index": i,
                    "q_index": row["extra_info"]["index"],
                    "n_correct": sum(corrects),
                    "pass_rate": sum(corrects) / len(corrects),
                    "budget": args.max_tokens,
                    "preds": preds,
                    "resp_lens": lens,
                    "finish_reasons": [o.finish_reason for o in out.outputs],
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done[i] = rec
            fout.flush()
            dt = time.time() - t_chunk
            done_this_run = len(done) - done_at_start
            eta = (len(rows) - len(done)) * (time.time() - t0) / max(done_this_run, 1)
            chunk_tokens = sum(l for i in todo for l in done[i]["resp_lens"])
            print(
                f"[eval] {len(done)}/{len(rows)} done | chunk {dt:.0f}s | {chunk_tokens/dt:.0f} tok/s "
                f"| total {time.time()-t0:.0f}s | ETA {eta/3600:.2f}h",
                flush=True,
            )

    print(f"[eval] ALL DONE in {(time.time()-t0)/3600:.2f}h -> {results_path}", flush=True)


if __name__ == "__main__":
    main()
