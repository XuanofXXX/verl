# Shared data and agent settings for the two A1R1 mixed GRPO launchers.
# Source after setting VERL_DIR, ROLLOUT_TOOL_FORMAT and the training parameters.
math_dir=${MATH_DATA_DIR:-"${VERL_DIR}/../../../chenxinzhu/math_datasets"}
code_dir=${CODECONTESTS_DATA_DIR:-"${VERL_DIR}/data/codecontests_checkers_filtered_quarantine_20261022"}
alf_dir=${ALFWORLD_DATA_DIR:-"${VERL_DIR}/data/alfworld"}
tmax_dir=${TMAX_DATA_DIR:-"${VERL_DIR}/data/tmax_me2b/subset100"}
export TMAX_AGENT_CONFIG="${tmax_dir}/agent_loop.yaml"
export VERL_CONFIG_PATH="${VERL_DIR}/verl/trainer/config"
export VERL_CONFIG_NAME=ppo_tmax_me2b
export RUNTIME_ENV="${tmax_dir}/runtime_env.yaml"
export CUSTOM_REWARD_FUNCTION_PATH="${VERL_DIR}/examples/mixed_grpo/reward.py"
export CODECONTESTS_TESTLIB=${CODECONTESTS_TESTLIB:-"${VERL_DIR}/data/codecontestsplus_runtime/testlib.h"}
export CODECONTESTS_LOCAL_CONCURRENCY=${CODECONTESTS_LOCAL_CONCURRENCY:-64}
unset E2B_API_KEY

# V1 shuffles all prompts. Repeat only the small TMax train split if requested.
if [[ ! ${TMAX_TRAIN_REPEAT:-1} =~ ^[1-9][0-9]*$ ]]; then
    echo "TMAX_TRAIN_REPEAT must be a positive integer" >&2
    exit 1
fi
train_files=("${math_dir}/dapo-17k.parquet" "${code_dir}/train.parquet" "${alf_dir}/train.parquet")
for ((i=0; i<${TMAX_TRAIN_REPEAT:-1}; i++)); do
    train_files+=("${tmax_dir}/train.parquet")
done
val_files=("${math_dir}/merged_test_dataset.parquet" "${code_dir}/valid.parquet"
           "${alf_dir}/valid_seen.parquet" "${alf_dir}/valid_unseen.parquet" "${tmax_dir}/valid.parquet")
for file in "${train_files[@]}" "${val_files[@]}" "${CODECONTESTS_TESTLIB}"; do
    [[ -f ${file} ]] || { echo "Missing mixed GRPO input: ${file}" >&2; exit 1; }
done
command -v "${CXX:-g++}" >/dev/null
"${VERL_DIR}/.venv/bin/python" -m examples.tmax.configure_me2b --preflight "${TMAX_AGENT_CONFIG}" >&2

printf -v train_list "'%s'," "${train_files[@]}"
printf -v val_list '%s,' "${val_files[@]}"
export TRAIN_DATA_PATH="[${train_list%,}]"
export TEST_DATA_PATH="${val_list%,}"

# The worker loads one YAML list. Publish an immutable copy on the shared disk
# so both nodes see the exact ME2B settings and ALFWorld limits used by this run.
mix_config_dir=${MIX_CONFIG_DIR:-"${VERL_DIR}/data/mixed_grpo"}
mkdir -p "${mix_config_dir}"
agent_tmp=$(mktemp "${mix_config_dir}/.agent_loops.XXXXXXXX")
trap 'rm -f -- "${agent_tmp}"' EXIT
cat "${TMAX_AGENT_CONFIG}" "${VERL_DIR}/examples/alfworld/agent_loop.yaml" > "${agent_tmp}"
digest=$(sha256sum "${agent_tmp}")
agent_config="${mix_config_dir}/agent_loops_${digest%% *}.yaml"
mv -f -- "${agent_tmp}" "${agent_config}"
trap - EXIT

EXTRA=(
    "data.custom_cls.path=pkg://examples.mixed_grpo.dataset"
    "data.custom_cls.name=MixedTaskDataset"
    "data.val_batch_size=32"
    "actor_rollout_ref.rollout.agent.default_agent_loop=single_turn_agent"
    "actor_rollout_ref.rollout.agent.agent_loop_config_path='${agent_config}'"
    "actor_rollout_ref.rollout.multi_turn.format=${ROLLOUT_TOOL_FORMAT}"
    "actor_rollout_ref.rollout.val_kwargs.n=1"
    "trainer.validation_pass_at_ks=[1]"
    "actor_rollout_ref.model.use_fused_kernels=false"
    '+actor_rollout_ref.actor.use_rollout_log_probs=${algorithm.rollout_correction.bypass_mode}'
    '++actor_rollout_ref.rollout.checkpoint_engine.engine_kwargs.nccl.multi_sender=true'
    "++reward.worker_env_vars.CODECONTESTS_TESTLIB='${CODECONTESTS_TESTLIB}'"
    "trainer.resume_mode=disable"
)
