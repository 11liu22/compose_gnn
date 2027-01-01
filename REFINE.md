# Compose-GNN Refine
在原仓库根目录运行。冻结 V3 和 V4 的四份生成器，结合主方向、幅值和旧预测，在 64×64 网格上训练卷积修正网络。仅用于研究。
## 复现
Python 3.10，执行 `python -m pip install -r requirements-1224.txt`。自备 240 组带标注 CSV，路径为 `1224/ljl1/ljl1_merged_nodes.csv` 和 `1224/ljl1/ljl1_merged_edges.csv`，依次到 ljl240。未附原始数据。
1. `python evaluate_1224.py` 生成 refine_cache。
2. 可选运行 `python refine.py` 重新训练。固定种子 42，按案例划分 192/24/24。
3. `python test_refine.py` 优先加载 refine_results 下重训的权重，否则使用根目录的 refine.pt。打开 refine_results/index.html 查看结果。

24 组留出案例的区域 Dice 平均值，奇异点 0.822，M1 0.780，M2 0.722，合并线场 0.750。旧权重逐项最佳分别为 0.353、0.365、0.288、0.316。旧模型预测阈值 0.5，修正阈值由验证集选择。旧模型输入按全批特征归一化。该测试衡量标注附近的区域重合度，未验证外部数据或曲线拓扑。
