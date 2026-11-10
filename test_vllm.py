from vllm import LLM, SamplingParams

MODEL = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507"

# 关键：复刻崩掉的配置 —— TP=8 + expert_parallel + A100(cc8.0)
# custom_all_reduce 是 TP 通信路径,必须 TP>=2 才会触发;TP=1 不会复现,别用 TP=1 测
llm = LLM(
    model=MODEL,
    tensor_parallel_size=8,
    enable_expert_parallel=True,  # 对应你跑的 EP=8
    gpu_memory_utilization=0.9,  # 独立测,不用像训练那样压到 0.25
    max_model_len=4096,
    enforce_eager=False,  # 保留 cudagraph 路径,更接近原配置
)

out = llm.generate(["1+1等于几?请简短回答。"], SamplingParams(max_tokens=32, temperature=0))
print("=== RESULT ===")
print(out[0].outputs[0].text)
