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

# 获取数据集参数
DATASET=${1:-beibei}

echo "开始运行MixRec，数据集: $DATASET"

# 根据数据集设置不同的超参数（参考原始实现）
case $DATASET in
    "beibei")
        echo "使用beibei数据集参数..."
        python -m main --data beibei --device cuda --latdim 16 --hyperNum 128 --gnn_layer 2 --behNum 3 --version auto
        ;;
    "tmall")
        echo "使用tmall数据集参数..."
        python -m main --data tmall --device cuda --latdim 16 --hyperNum 128 --gnn_layer 2 --behNum 4 --version auto
        ;;
    "ijcai")
        echo "使用ijcai数据集参数..."
        python -m main --data ijcai --device cuda --latdim 16 --hyperNum 128 --gnn_layer 2 --behNum 4 --version auto
        ;;
    *)
        echo "未知数据集: $DATASET"
        echo "支持的数据集: beibei, tmall, ijcai"
        echo "使用方法: sh run_mixrec.sh [dataset]"
        exit 1
        ;;
esac