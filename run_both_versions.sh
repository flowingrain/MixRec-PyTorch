#!/bin/bash

# 运行MixRec和MixRec_bei两个版本的对比实验

echo "=== 运行MixRec版本 (tmall数据集) ==="
python main.py --data tmall --version mixrec --epoch 5 --device cuda

echo ""
echo "=== 运行MixRec_bei版本 (beibei数据集) ==="
python main.py --data beibei --version mixrec_bei --epoch 5 --device cuda

echo ""
echo "=== 运行MixRec版本 (beibei数据集) ==="
python main.py --data beibei --version mixrec --epoch 5 --device cuda

echo ""
echo "=== 运行MixRec_bei版本 (tmall数据集) ==="
python main.py --data tmall --version mixrec_bei --epoch 5 --device cuda

echo ""
echo "=== 所有实验完成 ==="
