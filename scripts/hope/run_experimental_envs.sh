#!/usr/bin/env bash
# Runner for uncommitted experimental environments (EFE MetaWorld+, ScienceWorld, Mixed GRPO).
# Keep this script untracked until these environments have completed experiment validation.
set -euo pipefail

VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
PYTHON="${VERL_DIR}/.venv/bin/python"
MODEL_PATH=${MODEL_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"}

usage() {
    cat <<'EOF'
Usage: bash scripts/hope/run_experimental_envs.sh <subcommand> [extra args...]

EFE MetaWorld+ (examples/efe/):
  efe-cpu           Run CPU unit tests for EFE + TMax
  efe-prepare       Prepare output/efe/prepared/{agent_loop.yaml,smoke.parquet,manifest.json}
  efe-qualify       Run 3-trial sandbox qualification (empty / zero-action / reference)
  efe-eval          Batch evaluate against an existing vLLM server (set VLLM_BASE_URL, default http://127.0.0.1:18080/v1)

ScienceWorld (examples/scienceworld/):
  sw-cpu            Run CPU unit tests for ScienceWorld + ALFWorld validation
  sw-serve          Start ScienceWorld CPU HTTP server (requires SCIWORLD_PYTHON, default port 36001)
  sw-eval-check     Dry-run (--check) Qwen3.5 ALFWorld + ScienceWorld periodic validation config
  sw-eval-submit    Submit Qwen3.5 ALFWorld + ScienceWorld periodic validation via run_afo (default 2 workers)

Mixed GRPO (examples/mixed_grpo/):
  mixed-cpu         Run CPU unit tests for Mixed GRPO dataset & reward
  mixed-check       Dry-run (--check) Qwen3.5 Mixed GRPO config
  mixed-qwen35      Submit Qwen3.5 Mixed GRPO via run_afo (default 4 workers: A2R2)
  mixed-ling3       Submit Ling3 Mixed GRPO via run_afo (default 2 workers: A1R1)

All CPU tests:
  all-cpu           Run efe-cpu + sw-cpu + mixed-cpu
EOF
}

cd "$VERL_DIR"
cmd=${1:-}
[[ -n "$cmd" ]] || { usage; exit 2; }
shift

case "$cmd" in
    efe-cpu)
        exec env OMP_NUM_THREADS=1 "$PYTHON" -m pytest -q \
            tests/experimental/agent_loop/test_efe_on_cpu.py \
            tests/experimental/agent_loop/test_efe_evaluate_on_cpu.py \
            "$@"
        ;;
    efe-prepare)
        exec "$PYTHON" -m examples.efe.prepare "$@"
        ;;
    efe-qualify)
        exec env OMP_NUM_THREADS=1 "$PYTHON" -m examples.efe.smoke qualify "$@"
        ;;
    efe-eval)
        base_url=${VLLM_BASE_URL:-http://127.0.0.1:18080/v1}
        out_dir=${EFE_EVAL_OUT:-output/efe/eval-qwen35}
        exec env OMP_NUM_THREADS=1 "$PYTHON" -m examples.efe.evaluate \
            --base-url "$base_url" \
            --model-path "$MODEL_PATH" \
            --concurrency "${EFE_CONCURRENCY:-2}" \
            --output-dir "$out_dir" \
            "$@"
        ;;
    sw-cpu)
        bash -n examples/scienceworld/serve.sh
        exec "$PYTHON" -m pytest -q \
            tests/experimental/agent_loop/test_scienceworld_on_cpu.py \
            tests/trainer/ppo/v1/test_scienceworld_validation_on_cpu.py \
            tests/experimental/agent_loop/test_alfworld_on_cpu.py \
            "$@"
        ;;
    sw-serve)
        : "${SCIWORLD_PYTHON:?Set SCIWORLD_PYTHON to the dedicated ScienceWorld venv python}"
        export SCIWORLD_PORT=${SCIWORLD_PORT:-36001}
        exec bash examples/scienceworld/serve.sh "$@"
        ;;
    sw-eval-check)
        exec bash scripts/hope/alfworld/qwen35_grpo_alfworld_scienceworld_eval.sh --check "$@"
        ;;
    sw-eval-submit)
        workers=${NUM_WORKERS:-2}
        cd "$VERL_DIR/scripts/hope"
        exec ./run_afo alfworld/qwen35_grpo_alfworld_scienceworld_eval.sh "$workers" "$@"
        ;;
    mixed-cpu)
        exec "$PYTHON" -m pytest -q tests/scripts/test_mixed_grpo_on_cpu.py "$@"
        ;;
    mixed-check)
        exec bash scripts/hope/mixed/qwen35_grpo_mixed_a2r2.sh --check "$@"
        ;;
    mixed-qwen35)
        workers=${NUM_WORKERS:-4}
        cd "$VERL_DIR/scripts/hope"
        exec ./run_afo mixed/qwen35_grpo_mixed_a2r2.sh "$workers" "$@"
        ;;
    mixed-ling3)
        workers=${NUM_WORKERS:-2}
        cd "$VERL_DIR/scripts/hope"
        exec ./run_afo mixed/ling3_grpo_mixed_a1r1.sh "$workers" "$@"
        ;;
    all-cpu)
        exec env OMP_NUM_THREADS=1 "$PYTHON" -m pytest -q \
            tests/experimental/agent_loop/test_efe_on_cpu.py \
            tests/experimental/agent_loop/test_efe_evaluate_on_cpu.py \
            tests/experimental/agent_loop/test_scienceworld_on_cpu.py \
            tests/trainer/ppo/v1/test_scienceworld_validation_on_cpu.py \
            tests/scripts/test_mixed_grpo_on_cpu.py \
            "$@"
        ;;
    *)
        usage
        exit 2
        ;;
esac
