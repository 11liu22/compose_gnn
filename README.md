# Compose-GNN: 基于 GAN 的图神经网络楼板应力场预测

使用 GAN + GNN 架构，从楼板有限元网格中同时预测**奇异点（应力集中）**和 **PSL 主应力线**。

## 项目概览

```
compose_gnn/
├── train_pure_gat.py              # Exp7: 纯 GAT 基线（无 GAN）
├── train_edge_aware_gan.py        # Exp8: Edge-Aware 判别器 GAN
├── train_focal_gan.py             # Exp9: Focal + Dice Loss GAN
├── train_combined_gan.py          # Exp10: Edge-Aware + Focal/Dice 组合
├── loss.py                        # 多任务损失函数（Focal + Dice + L1）
├── models/                        # 模型定义
│   ├── gan_models.py              # Generator / Discriminator GNN
│   └── cgan.py                    # cGAN 变体
├── notebooks/                     # Jupyter 分析笔记
├── dashboard/                     # 训练监控面板
├── utils/                         # 数据增强 & 可视化工具
├── datasets/                      # PyG 图数据集
├── trained_model/                 # 训练产出（按实验分类）
├── logs/                          # 运行日志
└── experiment_log.md              # 详细实验记录
```

## 数据集

| 文件 | 大小 | 说明 |
|------|------|------|
| `datasets/merged_25cases_continuous.pt` | 53MB | 25 个楼板案例，连续概率标签 |
| `datasets/merged_25cases_continuous_augmented_x7.pt` | 422MB | 增强版（7x 数据增强），200 图 |

每个图是一个 `torch_geometric.data.Data` 对象：

| 属性 | 维度 | 含义 |
|------|------|------|
| `x` | `[N, 12]` | 节点特征（坐标、主应力方向/幅值等） |
| `y_node` | `[N, 1]` | 奇异点连续概率 |
| `y_edge` | `[E, 2]` | PSL 连续概率（M1/M2 两向） |
| `edge_index` | `[2, E]` | FEM 网格邻接 |

## 实验进展

### 当前最佳 (E7-E10, BS=2 完整训练，300 epochs)

| 实验 | Sing AUC | Sing Dice | Edge AUC | Edge Dice | M1 AUC | M1 Dice | 训练稳定性 |
|------|:--------:|:---------:|:--------:|:---------:|:------:|:-------:|:----------:|
| **Exp10 Combined** 🏆 | **0.9558** @E296 | 0.328 @E296 | **0.6573** @E185 | **0.345** @E186 | **0.696** @E186 | **0.351** @E296 | ✅ 稳定 |
| Exp9 Focal+Dice | 0.9224 @E277 | **0.386** @E277 | 0.6527 @E299 | 0.327 @E299 | 0.708 @E299 | 0.345 @E194 | ✅ 稳定 |
| Exp8 Edge-Aware | 0.9244 @E212 | 0.334 @E212 | 0.6404 @E217 | 0.319 @E284 | 0.676 @E263 | 0.339 @E263 | ✅ 稳定 |
| Exp7 Pure GAT | 0.5961 @E1 | **0.000** | 0.6372 @E231 | 0.320 @E199 | 0.634 @E236 | 0.346 @E58 | ⚠️ 退化 |

> 💡 **关键发现**：
> - **Combined** (Edge-Aware D + Focal/Dice Loss) 在 Sing AUC (0.956)、Edge AUC (0.657)、Edge Dice (0.345) 上全面最优
> - Pure GAT 的 Sing Dice 始终为 0.000，验证了 GAN 框架对奇异点预测的**必要性**
> - Focal+Dice 保持最高的 Sing Dice (0.386)，Focal Loss 对定位精度改善最显著

### BS=1 批次（已完成 ✅）

| 实验 | Sing AUC | Sing Dice | Edge AUC | Edge Dice | 状态 |
|------|:--------:|:---------:|:--------:|:---------:|:----:|
| Exp7 Pure GAT | 0.503 @E13 | **0.000** | 0.613 | 0.251 | ✅ 300/300 |
| Exp8 Edge-Aware | **0.944** @E248 | **0.299** @E296 | 0.642 @E100 | 0.273 @E268 | ⚠️ 299/300 |
| Exp9 Focal+Dice | 0.938 @E259 | 0.272 @E175 | 0.640 @E198 | 0.282 @E256 | ✅ 300/300 |
| Exp10 Combined | 0.943 @E59 | 0.231 @E111 | 0.660 @E156 | 0.285 @E98 | ⚠️ 294/300 |

> 📌 **BS=1 结论**：Sing AUC 不降反升，但所有 Dice 指标均差于 BS=2（定位精度下降 14-30%）。**BS=2 确认为推荐配置。**

### 历史版本演进

| 版本 | 方案 | Sing Dice | Edge Dice | Sing AUC | 要点 |
|------|------|:---------:|:---------:|:--------:|------|
| v2 Hinge | GAT GAN | 0.170 | 0.262 | 0.767 | D 崩塌 |
| v3 Hinge | +R1 + Label Smooth + 不平衡LR | 0.386 | 0.322 | 0.925 | ✅ 基准方案 |
| v3 LSGAN | LS loss 对比 | 0.000 | 0.325 | 0.577 | Sing 坍塌 |
| v5 GAT | GNN 对比基准 | **0.409** | 0.316 | 0.925 | 历史最优 Sing Dice |
| v5 SAGE/GCN | 消融实验 | 0.165–0.240 | 0.304–0.316 | — | GAT 显著优于其他 |
| v5 Physics C | GAT + 物理约束 | 0.382 | 0.316 | — | 物理约束有效 |
| **E10 Combined** 🏆 | Edge-Aware D + Focal/Dice | 0.328 | **0.345** | **0.956** | 当前最佳综合方案 |
| **E9 Focal+Dice** | Focal + Dice Loss | **0.386** | 0.327 | 0.922 | 最佳 Sing Dice |

完整记录见 [`experiment_log.md`](experiment_log.md)。

## 快速开始

### 环境

```bash
pip install torch torch-geometric
# 推荐使用 conda 环境 torch24_py312 (PyTorch 2.8.0+cu129, PyG 2.7.0)
```

### 训练

```bash
# BS=2 并行训练（4 实验同时运行，约需 22GB GPU 显存）
export PYTHONPATH=.
python train_pure_gat.py       --batch_size 2 --epochs 300  # Exp7: 纯 GAT 基线
python train_edge_aware_gan.py --batch_size 2 --epochs 300  # Exp8: Edge-Aware D
python train_focal_gan.py      --batch_size 2 --epochs 300  # Exp9: Focal+Dice
python train_combined_gan.py   --batch_size 2 --epochs 300  # Exp10: 组合方案
```

### 使用最佳模型推理

```python
import torch
from models.gan_models import GeneratorGNN, EdgeAwareDiscriminatorGNN

# 加载数据
dataset = torch.load('datasets/merged_25cases_continuous_augmented_x7.pt', weights_only=False)

# 加载 E10 Combined 最佳模型（当前最优）
ckpt = torch.load(
    'trained_model/combined/2026_07_22_1659/combined_edge_aware_focal/best_sing.pth',
    weights_only=False
)
model = GeneratorGNN(input_dim=12, hidden_dim=128, hidden_dim2=64, gnn_type='gat')
model.load_state_dict(ckpt['G'])
model.eval()

# 推理
data = dataset[0]
with torch.no_grad():
    sing_prob, edge_prob = model(data)
```

### 监控面板

```bash
python dashboard/monitor_server.py --port 8080
# 浏览器打开 http://localhost:8080
```

## 模型权重

ModelScope 仓库：`karos1214/compose-gnn`

| 权重 | 路径 | Sing AUC | Sing Dice | Edge Dice |
|------|------|:--------:|:---------:|:---------:|
| **E10 Combined** 🏆 | `trained_model/combined/.../best_sing.pth` | **0.956** | 0.328 | 0.345 |
| E9 Focal+Dice | `trained_model/focal_gan/.../best_sing.pth` | 0.922 | 0.386 | 0.327 |
| E8 Edge-Aware | `trained_model/edge_aware/.../best_sing.pth` | 0.924 | 0.334 | 0.319 |
| V3 Hinge — 最佳 Sing | ModelScope `models/v3_hinge/best_sing.pth` | 0.925 | 0.386 | 0.322 |
| V4 Hinge — 最佳 Sing (EMA) | ModelScope `models/v4_hinge/best_sing_ema.pth` | — | — | — |

## 引用

```bibtex
@misc{compose-gnn,
  title={Compose-GNN: GAN-based Stress Field Prediction for Concrete Slabs},
  author={Karos},
  year={2026},
}
```
