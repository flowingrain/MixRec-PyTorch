#!/bin/bash

# 设置环境变量避免MKL问题
export MKL_THREADING_LAYER=GNU
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MKL_DYNAMIC=FALSE

# 设置PyTorch相关环境变量
export TORCH_USE_CUDA_DSA=1
export CUDA_LAUNCH_BLOCKING=1

echo "环境变量已设置："
echo "MKL_THREADING_LAYER=$MKL_THREADING_LAYER"
echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
echo "MKL_NUM_THREADS=$MKL_NUM_THREADS"
echo "MKL_DYNAMIC=$MKL_DYNAMIC"

# 运行MixRec
echo "开始运行MixRec..."
python -m main --data beibei --device cuda --latdim 16
