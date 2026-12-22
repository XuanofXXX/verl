#!/usr/bin/env bash
# Qwen3.5-35B-A3B GRPO. DATA selects math (default), code, agentic (TMax/ME2B), or alfworld.
# Copy a short experiment script next to this file and export only its differences.
# Local example: DATA=code bash run_qwen35.sh --check trainer.test_freq=5
set -euo pipefail

########## Environment & Model ##########
export VERL_DIR=${VERL_DIR:-/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl}
export PATH="${VERL_DIR}/.venv/bin:${PATH}"
export MODEL_PATH=${MODEL_PATH:-"/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3.5-35B-A3B"}
export MODEL_NAME=qwen35_35b_a3b
export DIST_CKPT_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/models/Qwen3.5-35B-A3B-mcore"

export VERL_WANDB_LIVE_SYNC=1
export WANDB_MODE=offline

export TRUST_REMOTE_CODE=${TRUST_REMOTE_CODE:-true}

export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
export TORCH_NCCL_AVOID_RECORD_STREAMS=${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}

export FLA_CACHE_MODE=full
export FLA_CONFIG_DIR="${VERL_DIR}/scripts/hope/runtime_cache/fla_configs/a100"

########## Scenario data, reward and rollout ##########
DATA=${DATA:-math}
export DATA=${DATA,,}
scenario_args=()
if [[ $DATA == code || ( $DATA == math && ${BYPASS_MODE:-false} == true ) ]]; then
    # Only grade format on correct submissions, so all-wrong groups have zero reward variance.
    export THINK_FORMAT_PENALTY=${THINK_FORMAT_PENALTY:-0.1}
    scenario_args+=("+reward.reward_kwargs.think_format_correct_only=${THINK_FORMAT_CORRECT_ONLY:-true}")
else
    export THINK_FORMAT_PENALTY=${THINK_FORMAT_PENALTY:-1.0}
fi

case "$DATA" in
    math)
        export MAX_RESPONSE_LENGTH=$((32 * 1024))
        math_dir=${MATH_DATA_DIR:-"$VERL_DIR/data/math"}
        export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"$VERL_DIR/data/dapo_math_ranked_20261205/train.parquet"}
        export TEST_DATA_PATH=${TEST_DATA_PATH-"$math_dir/aime24.parquet,$math_dir/aime25.parquet,$math_dir/aime26.parquet"}
        # Match Code's binary task reward and only grade the final answer after thinking.
        if [[ -z ${CUSTOM_REWARD_FUNCTION_PATH:-} ]]; then
            export CUSTOM_REWARD_FUNCTION_PATH="$VERL_DIR/scripts/hope/qwen35/math_reward.py"
            scenario_args+=(
                '++reward.custom_reward_function.reward_kwargs.require_think_close=${data.apply_chat_template_kwargs.enable_thinking}'
            )
        fi
        export DATA_SHUFFLE=${DATA_SHUFFLE:-true}
        export VAL_ROLLOUT_N=${VAL_ROLLOUT_N:-8}
        export VALIDATION_PASS_AT_KS=${VALIDATION_PASS_AT_KS:-[1,2,3,4,8]}
        export OVERLAP_VALIDATION=${OVERLAP_VALIDATION:-true}
        ;;
    code)
        export CODECONTESTS_LOCAL_CONCURRENCY=96
        export VAL_BATCH_SIZE=96
        if [[ ${CODECONTESTS_MULTITURN:-1} == 1 ]]; then
            export RUN_PREFIX="${RUN_PREFIX}_multiturn"
            export VERL_CONFIG_NAME=ppo_codecontests_checkers_multiturn_qwen35.yaml
            export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192}
            public_tests_path="$VERL_DIR/data/codecontests_checkers_multiturn_filtered_20261013_timelimit_quarantine_20261022/train.parquet"
            export CUSTOM_REWARD_FUNCTION_PATH="$VERL_DIR/examples/codecontests/multiturn_reward.py"
            # Add public tools at load time. Keep the original ranked prompts and reward labels.
            scenario_args+=(
                "data.custom_cls.path='pkg://examples.codecontests.multiturn_dataset'"
                "data.custom_cls.name=CodeContestsMultiturnDataset"
                "++data.public_tests_path='${public_tests_path}'"
                "actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent"
                "actor_rollout_ref.rollout.agent.agent_loop_config_path='$VERL_DIR/examples/codecontests/agent_loop.yaml'"
                "actor_rollout_ref.rollout.multi_turn.tool_config_path='$VERL_DIR/examples/codecontests/tools.yaml'"
            )
        fi
        eval_dir=${CODE_EVAL_DIR:-"$VERL_DIR/data/codecontests_livecodebench_v6"}
        export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"$VERL_DIR/data/codecontests_ranked_psx27o1xrw45n801_quarantine_8568/train.parquet"}
        export TEST_DATA_PATH=${TEST_DATA_PATH-"$eval_dir/livecodebench_v6.parquet"}
        export CUSTOM_REWARD_FUNCTION_PATH=${CUSTOM_REWARD_FUNCTION_PATH:-"$VERL_DIR/examples/codecontests/livecodebench_reward.py"}
        export CODECONTESTS_TESTLIB=${CODECONTESTS_TESTLIB:-"$VERL_DIR/data/codecontestsplus_runtime/testlib.h"}
        export CODECONTESTS_PYTHON=/usr/local/conda/envs/py312/bin/python
        if [[ ${CODECONTESTS_MULTITURN:-1} == 1 ]]; then
            # Public tests run in agent workers, outside the reward worker environment.
            scenario_args+=(
                "++ray_kwargs.ray_init.runtime_env.env_vars.CODECONTESTS_PYTHON='${CODECONTESTS_PYTHON}'"
                "++ray_kwargs.ray_init.runtime_env.env_vars.CODECONTESTS_TESTLIB='${CODECONTESTS_TESTLIB}'"
                "++ray_kwargs.ray_init.runtime_env.env_vars.CODECONTESTS_FAST_START='${CODECONTESTS_FAST_START:-1}'"
            )
        fi
        # export DATA_SHUFFLE=${DATA_SHUFFLE:-false}
        if [[ -n ${CODECONTESTS_PYTHON:-} ]]; then
            scenario_args+=("++reward.worker_env_vars.CODECONTESTS_PYTHON='${CODECONTESTS_PYTHON}'")
        fi

        scenario_args+=(
            "++reward.custom_reward_function.reward_kwargs.livecodebench_judge='${eval_dir}/testing_util.py'"
            "++reward.worker_env_vars.CODECONTESTS_TESTLIB='${CODECONTESTS_TESTLIB}'"
            '++reward.custom_reward_function.reward_kwargs.require_think_close=${data.apply_chat_template_kwargs.enable_thinking}'
            "reward.num_workers=12"
        )
        ;;
    agentic)
        export TMAX_DATA_DIR=${TMAX_DATA_DIR:-"$VERL_DIR/data/tmax_me2b/pool4000"}
        agentic_dir="$TMAX_DATA_DIR/agentic"
        if [[ ! -f "$agentic_dir/trainer.yaml" || ! -f "$agentic_dir/test.parquet" ]]; then
            echo "Prepare the qualified pool with .venv/bin/python -m examples.tmax.prepare_agentic --pool '$TMAX_DATA_DIR'" >&2
            exit 1
        fi
        export TMAX_AGENT_CONFIG="$agentic_dir/agent_loop.yaml"
        export VERL_CONFIG_PATH="$agentic_dir" VERL_CONFIG_NAME=trainer.yaml
        export RUNTIME_ENV="$TMAX_DATA_DIR/runtime_env.yaml"
        export PYTHONPATH="$VERL_DIR:$VERL_DIR/benchmark${PYTHONPATH:+:$PYTHONPATH}"
        export TRAIN_DATA_PATH="$agentic_dir/train.parquet"
        export TEST_DATA_PATH="$agentic_dir/test.parquet"
        # The TMax agent returns the terminal task verifier's score.
        export CUSTOM_REWARD_FUNCTION_PATH="" ENABLE_THINKING=${ENABLE_THINKING:-false}
        export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-8192} MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-40960}
        export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-auto}
        export VAL_ROLLOUT_N=${VAL_ROLLOUT_N:-2} VALIDATION_PASS_AT_KS=${VALIDATION_PASS_AT_KS:-[1,2]}
        scenario_args+=(
            "actor_rollout_ref.rollout.agent.agent_loop_config_path='${TMAX_AGENT_CONFIG}'"
            "tmax.sandbox.command_timeout=${TMAX_COMMAND_TIMEOUT:-60}"
            "tmax.sandbox.episode_timeout=${TMAX_EPISODE_TIMEOUT:-600}"
            "tmax.sandbox.verifier_timeout_override=${TMAX_VERIFIER_TIMEOUT:-120}"
        )
        ;;
    alfworld)
        alf_dir=${ALFWORLD_DATA_DIR:-"$VERL_DIR/data/alfworld"}
        export TRAIN_DATA_PATH=${TRAIN_DATA_PATH:-"$alf_dir/train.parquet"}
        export TEST_DATA_PATH=${TEST_DATA_PATH-"$alf_dir/valid_seen.parquet,$alf_dir/valid_unseen.parquet"}
        export VERL_CONFIG_PATH="$VERL_DIR/verl/trainer/config" VERL_CONFIG_NAME=ppo_alfworld_trainer.yaml
        # The ALFWorld agent scores the completed episode.
        export CUSTOM_REWARD_FUNCTION_PATH="" ENABLE_THINKING=${ENABLE_THINKING:-false}
        ;;
    *)
        echo "Unknown DATA='$DATA'. Choose math, code, agentic, or alfworld." >&2
        exit 2
        ;;
esac


########## Algorithm ##########
export ADV_ESTIMATOR=${ADV_ESTIMATOR:-grpo}
export POLICY_LOSS_MODE=${POLICY_LOSS_MODE:-vanilla}
export BYPASS_MODE=${BYPASS_MODE:-false}
export USE_KL_IN_REWARD=${USE_KL_IN_REWARD:-false}
export USE_KL_LOSS=${USE_KL_LOSS:-false}
export ROUTING_REPLAY_MODE=${ROUTING_REPLAY_MODE:-R3}
export ENABLE_ROLLOUT_ROUTING_REPLAY=${ENABLE_ROLLOUT_ROUTING_REPLAY:-true}


export ENABLE_ROUTING_DRIFT_METRIC=${ENABLE_ROUTING_DRIFT_METRIC:-true}
export ENABLE_POLICY_ROUTER_DRIFT=${ENABLE_POLICY_ROUTER_DRIFT:-false}
export PARAMETER_METRICS_INTERVAL=${PARAMETER_METRICS_INTERVAL:-0}
export HIDDEN_STATE_METRICS_INTERVAL=${HIDDEN_STATE_METRICS_INTERVAL:-1}
export HIDDEN_STATE_METRICS_INCLUDE=${HIDDEN_STATE_METRICS_INCLUDE:-'["*.mlp"]'}


if [[ $ROUTING_REPLAY_MODE == R3 ]]; then
    export LOGPROB_DECOMPOSITION_INTERVAL=${LOGPROB_DECOMPOSITION_INTERVAL-1}
    export VERL_R3_PROFILE=${VERL_R3_PROFILE:-0}
    scenario_args+=("trainer.v1.r3_balance_sampled_rows=${R3_BALANCE_SAMPLED_ROWS:-true}")
    export PRECOMPUTE_OLD_LOG_PROBS=${PRECOMPUTE_OLD_LOG_PROBS:-true}
fi

########## Rollout ##########
if [[ $DATA == math || $DATA == code ]]; then
    ENABLE_INITIAL_ROLLOUT_CACHE=${ENABLE_INITIAL_ROLLOUT_CACHE:-true}
fi
if [[ ${ENABLE_INITIAL_ROLLOUT_CACHE:-false} == true || ${ENABLE_INITIAL_ROLLOUT_CACHE:-0} == 1 ]]; then
    cache_dir=${INITIAL_ROLLOUT_CACHE_DIR:-"$VERL_DIR/.cache/initial_rollout"}
    scenario_args+=("trainer.v1.initial_rollout_cache_dir='${cache_dir}'")
fi
export ENABLE_THINKING=${ENABLE_THINKING:-true}
export MAX_PROMPT_LENGTH=${MAX_PROMPT_LENGTH:-4096}
export MAX_RESPONSE_LENGTH=${MAX_RESPONSE_LENGTH:-16384}
export ROLLOUT_N=${ROLLOUT_N:-16}
export FILTER_GROUPS_ENABLE=${FILTER_GROUPS_ENABLE:-true}
export FILTER_GROUPS_METRIC=${FILTER_GROUPS_METRIC:-reward}
export NUM_WARMUP_BATCHES=${NUM_WARMUP_BATCHES:-2}
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.9}
export ROLLOUT_TP=${ROLLOUT_TP:-2}
export ROLLOUT_DP=${ROLLOUT_DP:-4}
export ROLLOUT_EP=${ROLLOUT_EP:-8}
export ROLLOUT_SCHEDULING_POLICY=priority
    

########## Training ##########
export TRAINER_MODE=${TRAINER_MODE:-separate_async}
export HYBRID_ROLLOUT_ENABLE_SWITCH=${HYBRID_ROLLOUT_ENABLE_SWITCH:-false}
export ACTOR_NNODES=${ACTOR_NNODES:-2}
export ROLLOUT_NNODES=${ROLLOUT_NNODES:-2}
export ACTOR_TP=${ACTOR_TP:-1}
export ACTOR_PP=${ACTOR_PP:-1}
export ACTOR_CP=${ACTOR_CP:-2}
export ACTOR_EP=${ACTOR_EP:-8}
export ACTOR_ETP=${ACTOR_ETP:-1}

# "auto" divides the full sequence across context-parallel ranks, rounding up.
if [[ ${PPO_MAX_TOKEN_LEN_PER_GPU:-} == auto ]]; then
    PPO_MAX_TOKEN_LEN_PER_GPU=$(((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + ACTOR_CP - 1) / ACTOR_CP))
fi
export PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-16384}
export PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-8}
export PARAMETER_SYNC_STEP=${PARAMETER_SYNC_STEP:-4}
# V1 counts one global step per weight sync (8 x 4 = 32 prompts by default).
export TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-$((PPO_MINI_BATCH_SIZE * PARAMETER_SYNC_STEP))}
export MAX_OFF_POLICY_THRESHOLD=${MAX_OFF_POLICY_THRESHOLD:-12}
export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-300}

export PARAM_OFFLOAD=${PARAM_OFFLOAD:-False}
export REF_PARAM_OFFLOAD=${REF_PARAM_OFFLOAD:-False}
export OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-False}
export OPTIMIZER_CPU_OFFLOAD=${OPTIMIZER_CPU_OFFLOAD:-False}
export VAL_BEFORE_TRAIN=${VAL_BEFORE_TRAIN:-false}

export TEST_FREQ=${TEST_FREQ:-10}
export SAVE_FREQ=${SAVE_FREQ:-20}

########## Experiment ##########
export RUN_PREFIX=${RUN_PREFIX:-${DATA}_grpo_a${ACTOR_NNODES}r${ROLLOUT_NNODES}_${ROUTING_REPLAY_MODE}}
export WANDB_PREFLIGHT=${WANDB_PREFLIGHT:-0}
export WANDB_TAGS=${WANDB_TAGS-"${MODEL_NAME},${DATA},grpo_no_kl,${TRAINER_MODE},${ROUTING_REPLAY_MODE}${WANDB_EXTRA_TAGS:+,${WANDB_EXTRA_TAGS}}"}

if [[ $DATA == agentic && ${1:-} != --check ]]; then
    "$VERL_DIR/.venv/bin/python" -m examples.tmax.configure_me2b \
        --preflight "$TMAX_AGENT_CONFIG" --train-batch-size "$TRAIN_BATCH_SIZE"
fi

# Keep --check first and caller overrides last.
args=()
if [[ ${1:-} == --check ]]; then
    args+=(--check)
    shift
fi
if [[ -n ${OVERLAP_VALIDATION:-} && ${TRAINER_MODE} == separate_async && ${HYBRID_ROLLOUT_ENABLE_SWITCH,,} == false ]]; then
    args+=("trainer.v1.separate_async.overlap_validation=${OVERLAP_VALIDATION}")
fi
args+=(
    "trainer.v1.sampler.max_off_policy_threshold=${MAX_OFF_POLICY_THRESHOLD}"
    '+actor_rollout_ref.actor.use_rollout_log_probs=${algorithm.rollout_correction.bypass_mode}'
    "actor_rollout_ref.rollout.max_num_seqs=${ROLLOUT_MAX_NUM_SEQS:-384}"
    "actor_rollout_ref.rollout.val_kwargs.n=${VAL_ROLLOUT_N:-4}"
    "trainer.validation_pass_at_ks=${VALIDATION_PASS_AT_KS:-[1,2,3,4]}"
    "data.val_batch_size=${VAL_BATCH_SIZE:-32}"
    "trainer.resume_mode=${RESUME_MODE:-disable}"
    "${scenario_args[@]}"
)
exec bash "$VERL_DIR/scripts/hope/qwen3_30a3b_template.sh" "${args[@]}" "$@"
