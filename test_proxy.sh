#!/bin/bash

proxies=(
    # "http://10.253.34.172:6666"
    # "http://172.18.58.201:8413"
    "http://10.229.18.23:3128"
    "http://10.229.18.27:8412"
    "http://10.217.142.63:8080"

)

for proxy in "${proxies[@]}"; do
    echo "========================================"
    echo "Testing proxy: $proxy"

    # 1. 查看公网出口 IP
    echo "[1] Public IP:"
    curl -sS --noproxy "" \
        --connect-timeout 5 --max-time 15 \
        -x "$proxy" https://api.ipify.org
    echo

    # 2. 测试 Hugging Face 连通性
    echo "[2] Hugging Face connectivity:"
    curl -sS -o /dev/null --noproxy "" \
        --connect-timeout 5 --max-time 15 \
        -x "$proxy" \
        -w 'HTTP: %{http_code} | Time: %{time_total}s\n' \
        https://huggingface.co

    # 3. 测试下载速度
    echo "[3] Download speed:"
    curl -L -sS -o /dev/null --noproxy "" \
        --connect-timeout 5 --max-time 30 \
        -x "$proxy" \
        -w 'HTTP: %{http_code} | Speed: %{speed_download} bytes/s | Time: %{time_total}s\n' \
        "https://huggingface.co/gpt2/resolve/main/config.json"


    # 测试 W&B 官网
    echo "[4] W&B Website:"
    curl -sS -o /dev/null --noproxy "" \
        --connect-timeout 5 --max-time 15 \
        -x "$proxy" \
        -w 'HTTP: %{http_code} | Time: %{time_total}s\n' \
        https://wandb.ai

    # 测试 W&B GraphQL API
    echo "[5] W&B GraphQL API:"
    curl -sS -o /dev/null --noproxy "" \
        --connect-timeout 5 --max-time 15 \
        -x "$proxy" \
        -H "Content-Type: application/json" \
        -d '{"query":"query { __typename }"}' \
        -w 'HTTP: %{http_code} | Time: %{time_total}s\n' \
        https://api.wandb.ai/graphql

    echo "========== $proxy =========="
    curl -sS --noproxy "" \
        --connect-timeout 5 --max-time 15 \
        -x "$proxy" \
        https://ipinfo.io/json
    echo
done