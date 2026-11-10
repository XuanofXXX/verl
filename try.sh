export PYTHONPATH="$/cfs_shtx5_serving_3/mlp/training/docker/user/hadoop-peisongpa-llm-dolphin/chenxinzhu/project/verl:${PYTHONPATH}"

# ===== debugpy 断点开关 =====
# 取消对应行的注释即可启用 VSCode attach 调试。launch.json 里有三个对应配置。
# 启用后 worker/server 会在启动时卡住等待 VSCode 连接，请及时 attach。
# ----- main 进程 (config/ray.init/调度) -> launch.json "Attach to verl main" -----
#export VERL_MAIN_DEBUGPY=1
#export VERL_MAIN_DEBUGPY_PORT=5680
# ----- actor worker (前向/反向/loss) -> launch.json "Attach to verl worker (actor)" -----
#export VERL_DEBUGPY=1
#export VERL_DEBUGPY_RANK=0
#export VERL_DEBUGPY_PORT=5678
# ----- rollout server (vLLM 编排) -> launch.json "Attach to verl rollout" -----
#export VERL_ROLLOUT_DEBUGPY=1
#export VERL_ROLLOUT_DEBUGPY_RANK=0
#export VERL_ROLLOUT_DEBUGPY_PORT=5679

python -m examples.try
