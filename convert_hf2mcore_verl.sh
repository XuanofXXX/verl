# env_path='/usr'
# export PATH="${env_path}/bin:$PATH"
# export CUDA_HOME=/usr/local/cuda
# export LD_LIBRARY_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH}
# export CUDNN_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn
# export CPLUS_INCLUDE_PATH=${env_path}/local/lib/python3.12/dist-packages/nvidia/cudnn/include

# export CUDA_HOME=/usr/local/cuda
# export PATH=$CUDA_HOME/bin:$PATH
# export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
# export LIBRARY_PATH=$CUDA_HOME/lib64:$LIBRARY_PATH
# export CPATH=$CUDA_HOME/include:$CPATH

cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/code/verl


hf_model=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-hmart-peisongpa/banma_aigc/model/huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507
mcore_model=/mnt/dolphinfs/hdd_pool/docker/user/hadoop-peisongpa-llm-dolphin/hadoop-peisongpa-llm-dolphin/xiachunxuan/models/Qwen3-30B-A3B-Instruct-2507-mcore
python -m scripts.converter_hf_to_mcore --hf_model_path ${hf_model} --output_path ${mcore_model}
