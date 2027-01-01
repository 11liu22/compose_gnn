# 楼板主弯矩方向场预测 · Pure U-Net

本版采用 128 × 128 网格和三次下采样，直接从有限元场预测奇异点、M1 和 M2 区域概率。训练和推理均不需要 GNN、PyTorch Geometric 或历史预测缓存。原项目来自 [qq735833085/compose_gnn](https://github.com/qq735833085/compose_gnn)，早期实验仅供历史对照。

## 技术路线

![纯 U-Net 技术路线](unet_route.svg)

每族用方向分量 u、v 和主弯矩幅值构造三个特征，即 u²−v²、2uv、ln(1+100|M|)。双角编码使方向反转不改变输入。按单例坐标范围映射到单位正方形，最近邻采样至规则网格。编码通道数 16、32、48、64，三次最大池化。解码依次使用双线性上采样、跳跃连接和双卷积，通道数 48、24、16。最后由 1×1 卷积和 Sigmoid 生成三张概率图。

## 运行

使用 Python 3.10，在本目录安装依赖。原始科研数据未随代码发布。

~~~bash
python -m pip install -r requirements-unet.txt
python unet_predict.py data/ljl241
python unet_test.py data
python unet_test.py reference --extra
python unet_train.py data
python unet_test.py data --weights runs/trained.pt
~~~

单案预测只需一个文件夹，例如 ljl241，内含同名前缀的两个 CSV。节点表 ljl241_merged_nodes.csv 必需字段为 node_id、x、y、m1_vx、m1_vy、m1_abs、m2_vx、m2_vy、m2_abs。边表 ljl241_merged_edges.csv 需要 start_id、end_id。预测仅按白名单读取这些字段，输入单位和幅值尺度应与训练数据一致。

默认读取 unet128.pt。predictions 下的 NPZ 按原表行序保存 nodes 节点概率、edges 两列边概率（M1、M2）和 threshold 三项阈值。输出为区域概率，连续曲线需另做追踪。

训练及评分另需节点表 is_singularity 和边表 is_psl_1、is_psl_2。data 下按 ljl1 至 ljl240 排列，追加测试 reference 下为 ljl241 至 ljl244。随机种子 42，按案例划分 192/24/24，训练 35 轮，批量 8，AdamW 初始学习率 0.002，余弦退火。损失为软 Dice 损失加 0.35 倍加权二元交叉熵，正类权重 15、3、3。验证集选出第 32 轮，阈值为 0.80、0.65、0.65。重训写入 runs/trained.pt。

## 复核结果

| 案例 | 奇异点 Dice | M1 Dice | M2 Dice | 综合线场 Dice |
|---|---:|---:|---:|---:|
| 24 组留出 | 0.867 | 0.795 | 0.742 | 0.768 |
| 4 组同源追加 | 0.923 | 0.802 | 0.815 | 0.809 |

区域定义为距离标注最近的约 1% 节点和各族约 16% 的边。综合线场先合并两族再计算。已有实验多次查看这两批结果，4 组还经过几何筛选，尚不能证明跨来源泛化或中心线拓扑准确性。
