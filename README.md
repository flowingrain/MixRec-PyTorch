### MixRec-PyTorch

本仓库为 MixRec 的 PyTorch 复现，实现严格对齐原始 TensorFlow 版本的逻辑，支持 `mixrec` 与 `mixrec_bei` 两个变体，并提供 `auto` 模式按数据集自动选择版本（beibei→mixrec_bei，其余→mixrec）。

- **论文**: [WSDM 2025] MixRec: Heterogeneous Graph Collaborative Filtering（arXiv）
  - 链接: `https://arxiv.org/abs/2412.13825`
- **原始实现（TensorFlow）**: `baselines-raw/MixRec-main/MixRec/`

#### 环境需求
- Python 3.8+
- PyTorch >= 1.10

#### 快速开始
1) 进入目录并运行脚本
```bash
cd baselines-raw/MixRec-main/MixRec-PyTorch
sh run_mixrec.sh
```

2) 或手动运行
```bash
python main.py --data beibei --version auto
```

常用参数（见 `params.py`）
- `--data`: {beibei, tmall, ijcai}
- `--version`: {mixrec, mixrec_bei, auto}
- `--latdim`, `--hyperNum`, `--gnn_layer`, `--keepRate` 等

#### 版本说明
- `mixrec`: 原始 MixRec 实现（含超图 FC 层）。
- `mixrec_bei`: beibei 专用变体（去除超图 FC，消息传播加入固定行为权重 `[0.05, 0.8, 0.15]`）。
- `auto`: 根据数据集自动选择（beibei→mixrec_bei，其余→mixrec）。

#### 目录结构
- `model.py`: 模型定义（含两种版本、auto 模式）。
- `trainer.py`: 训练与数据张量化。
- `data_handler.py`: 数据载入与子图采样（与原实现一致）。
- `run_mixrec.sh`: 一键运行脚本。

如需严格复现实验表格，请使用与论文一致的数据与超参数设置。
