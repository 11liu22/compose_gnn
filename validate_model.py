#!/usr/bin/env python3
# validate_model.py — 快速模型验证服务器
# =============================================================================
# 加载训练好的模型 + 数据集，运行推理，提供 Web 可视化对比界面。
#
# 用法:
#   python validate_model.py                          # 自动加载最新 Combined 模型
#   python validate_model.py --model e10_combined     # 指定模型
#   python validate_model.py --model v3_hinge --port 8888
#   python validate_model.py --list                   # 列出可用模型
# =============================================================================

import os, sys, json, argparse, time
from http.server import HTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse
from collections import defaultdict

import torch
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

# 如果在 worktree 中，回退到原始 repo 路径（worktree 不含 datasets/trained_model）
_REPO_ROOT = BASE
if '.claude/worktrees/' in BASE:
    _REPO_ROOT = BASE.split('.claude/worktrees/')[0]
elif '.git/worktrees/' in BASE:
    _REPO_ROOT = BASE.split('.git/worktrees/')[0]

sys.path.insert(0, _REPO_ROOT)
sys.path.insert(0, BASE)  # worktree 中可能有更新的模型代码

from models.gan_models import GeneratorGNN

# ========================= 配置 =========================
DATA_PATH = os.path.join(_REPO_ROOT, 'datasets', '03_graph', 'merged_25cases_continuous_augmented_x7.pt')
MODEL_ROOT = os.path.join(_REPO_ROOT, 'trained_model')
PORT = 8766

print(f'[init] Repo root: {_REPO_ROOT}')
print(f'[init] Data path: {DATA_PATH}')
print(f'[init] Model root: {MODEL_ROOT}')

# 可用的模型 checkpoint 注册表
MODEL_REGISTRY = {
    'e10_combined': {
        'name': 'E10 Combined (Edge-Aware D + Focal/Dice)',
        'path': 'e10_combined/best_sing.pth',
        'description': '当前最佳综合方案: Sing AUC 0.956, Edge Dice 0.345',
    },
    'e9_focal_dice': {
        'name': 'E9 Focal+Dice',
        'path': 'e9_focal_dice/best_sing.pth',
        'description': '最高 Sing Dice 0.386: Focal+Dice Loss',
    },
    'e8_edge_aware': {
        'name': 'E8 Edge-Aware D',
        'path': 'e8_edge_aware/best_sing.pth',
        'description': 'Edge-Aware 判别器: Sing AUC 0.924',
    },
    'e7_pure_gat': {
        'name': 'E7 Pure GAT (无GAN)',
        'path': 'e7_pure_gat/best_edge.pth',
        'description': '纯 L1 重建基线: Sing Dice 0.000',
    },
    'v3_hinge': {
        'name': 'V3 Hinge GAN (稳定基线)',
        'path': 'v3_hinge/best_sing.pth',
        'description': '最早稳定框架: Sing AUC 0.925, Dice 0.386',
    },
    'combined_latest': {
        'name': 'Combined (2026-07-28)',
        'path': 'combined/2026_07_28_1833/combined_edge_aware_focal/best_sing.pth',
        'description': '最新 Combined 训练产出',
    },
    'edge_aware_latest': {
        'name': 'Edge-Aware (2026-07-28)',
        'path': 'edge_aware/2026_07_28_1832/edge_aware_gat_hinge/best_sing.pth',
        'description': '最新 Edge-Aware 训练产出',
    },
    'focal_latest': {
        'name': 'Focal+Dice (2026-07-28)',
        'path': 'focal_gan/2026_07_28_1833/focal_dice_gat_hinge/best_sing.pth',
        'description': '最新 Focal+Dice 训练产出',
    },
    'pure_gat_latest': {
        'name': 'Pure GAT (2026-07-28)',
        'path': 'pure_gat/2026_07_28_1832/pure_gat_l1/best_edge.pth',
        'description': '最新 Pure GAT 训练产出',
    },
}


# ========================= 全局状态 =========================
DATASET = None
MODEL = None
CURRENT_MODEL_KEY = None
PREDICTIONS = None  # list of dicts: {node_pred, edge_pred, metrics}
GLOBAL_METRICS = None


def load_dataset():
    global DATASET
    if DATASET is None:
        print(f'Loading dataset: {DATA_PATH}')
        t0 = time.time()
        DATASET = torch.load(DATA_PATH, weights_only=False)
        print(f'  {len(DATASET)} graphs loaded ({time.time() - t0:.1f}s)')
    return DATASET


def load_model(model_key: str):
    """加载指定模型并运行全量推理缓存"""
    global MODEL, CURRENT_MODEL_KEY, PREDICTIONS, GLOBAL_METRICS

    if model_key == CURRENT_MODEL_KEY and PREDICTIONS is not None:
        return  # 已加载，跳过

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f'Unknown model: {model_key}. Available: {list(MODEL_REGISTRY.keys())}')

    info = MODEL_REGISTRY[model_key]
    ckpt_path = os.path.join(MODEL_ROOT, info['path'])

    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

    print(f'\nLoading model: {info["name"]}')
    print(f'  Checkpoint: {ckpt_path}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载 Generator
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    G = GeneratorGNN(input_dim=12, hidden_dim=128, hidden_dim2=64,
                      gnn_type='gat', dropout=0.1).to(device)
    G.load_state_dict(ckpt['G'])
    G.eval()
    MODEL = G

    # 运行全量推理
    dataset = load_dataset()
    print(f'  Running inference on {len(dataset)} graphs...')
    t0 = time.time()

    PREDICTIONS = []
    with torch.no_grad():
        for i, data in enumerate(dataset):
            data = data.to(device)
            node_pred, edge_pred = G(data)

            edge_pred_np = edge_pred.cpu().numpy()  # [2E, 2]
            node_pred_np = node_pred.cpu().numpy().ravel()

            y_node = data.y_node.cpu().numpy().ravel()
            y_edge = data.y_edge.cpu().numpy()  # [2E, 2]

            metrics = compute_graph_metrics(node_pred_np, edge_pred_np, y_node, y_edge)

            PREDICTIONS.append({
                'node_pred': node_pred_np,
                'edge_pred': edge_pred_np,
                'metrics': metrics,
            })

    elapsed = time.time() - t0
    CURRENT_MODEL_KEY = model_key
    GLOBAL_METRICS = aggregate_metrics(PREDICTIONS)

    print(f'  Done in {elapsed:.1f}s ({elapsed/len(dataset)*1000:.0f}ms/graph)')
    gm = GLOBAL_METRICS
    print(f'  Global — Sing AUC: {gm["sing_auc"]["mean"]:.4f}  '
          f'Sing Dice: {gm["sing_dice"]["mean"]:.4f}  '
          f'Edge AUC: {gm["edge_auc"]["mean"]:.4f}  '
          f'Edge Dice: {gm["edge_dice"]["mean"]:.4f}')

    return MODEL


# ========================= 指标计算 =========================
def compute_graph_metrics(node_pred, edge_pred, node_target, edge_target):
    """计算单图所有指标"""
    try:
        from sklearn.metrics import roc_auc_score
    except ImportError:
        def roc_auc_score(yt, yp):
            return 0.5

    result = {}
    nt_flat = node_target.ravel()
    np_flat = node_pred.ravel()

    # --- Sing AUC ---
    if nt_flat.max() > 0:
        th = np.percentile(nt_flat, 99)
        sb = (nt_flat > th).astype(int)
        if sb.sum() > 0 and sb.sum() < len(sb):
            result['sing_auc'] = float(roc_auc_score(sb, np_flat))
        else:
            result['sing_auc'] = 0.5
    else:
        result['sing_auc'] = 0.5

    # --- Sing Dice ---
    pb = (np_flat > 0.5).astype(int)
    tb = (nt_flat > 0.5).astype(int)
    result['sing_dice'] = float(2 * (pb * tb).sum() / (pb.sum() + tb.sum() + 1e-8))
    result['sing_precision'] = float((pb * tb).sum() / (pb.sum() + 1e-8))
    result['sing_recall'] = float((pb * tb).sum() / (tb.sum() + 1e-8))
    result['sing_gt_pos'] = int(tb.sum())
    result['sing_pred_pos'] = int(pb.sum())

    # --- M1/M2 ---
    m1_pred, m1_target = edge_pred[:, 0], edge_target[:, 0]
    m2_pred, m2_target = edge_pred[:, 1], edge_target[:, 1]

    for label, pp, tt in [('m1', m1_pred, m1_target), ('m2', m2_pred, m2_target)]:
        th = np.percentile(tt, 84) if tt.max() > 0 else 0.5
        tb2 = (tt > th).astype(int)
        result[f'{label}_auc'] = float(roc_auc_score(tb2, pp)) if tb2.sum() > 0 and tb2.sum() < len(tb2) else 0.5
        pb2 = (pp > 0.5).astype(int)
        result[f'{label}_dice'] = float(2 * (pb2 * tb2).sum() / (pb2.sum() + tb2.sum() + 1e-8))

    # --- Edge pooled ---
    ea_target = np.concatenate([
        (m1_target > np.percentile(m1_target, 84) if m1_target.max() > 0 else 0).astype(int),
        (m2_target > np.percentile(m2_target, 84) if m2_target.max() > 0 else 0).astype(int),
    ])
    ea_pred = np.concatenate([m1_pred, m2_pred])
    result['edge_auc'] = float(roc_auc_score(ea_target, ea_pred)) if ea_target.sum() > 0 and ea_target.sum() < len(ea_target) else 0.5
    ea_pb = (ea_pred > 0.5).astype(int)
    result['edge_dice'] = float(2 * (ea_pb * ea_target).sum() / (ea_pb.sum() + ea_target.sum() + 1e-8))

    # --- Error ---
    result['sing_mae'] = float(np.abs(np_flat - nt_flat).mean())
    result['sing_rmse'] = float(np.sqrt(((np_flat - nt_flat) ** 2).mean()))
    result['m1_mae'] = float(np.abs(m1_pred - m1_target).mean())
    result['m2_mae'] = float(np.abs(m2_pred - m2_target).mean())

    return result


def aggregate_metrics(predictions):
    """汇总全量指标统计"""
    agg = defaultdict(list)
    for p in predictions:
        for k, v in p['metrics'].items():
            agg[k].append(v)

    result = {}
    for k, vs in agg.items():
        result[k] = {
            'mean': float(np.mean(vs)),
            'std': float(np.std(vs)),
            'min': float(np.min(vs)),
            'max': float(np.max(vs)),
            'median': float(np.median(vs)),
        }
    return result


# ========================= HTTP 服务器 =========================
class ValidateHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=BASE, **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        # ---- 模型列表 ----
        if path == '/api/models':
            self.send_json({
                'models': [
                    {
                        'key': k,
                        'name': v['name'],
                        'description': v['description'],
                        'loaded': (k == CURRENT_MODEL_KEY),
                    }
                    for k, v in MODEL_REGISTRY.items()
                ],
                'current_model': CURRENT_MODEL_KEY,
            })
            return

        # ---- 加载模型 ----
        if path.startswith('/api/load_model/'):
            model_key = path.replace('/api/load_model/', '')
            try:
                load_model(model_key)
                self.send_json({
                    'ok': True,
                    'model': MODEL_REGISTRY[model_key]['name'],
                    'global_metrics': GLOBAL_METRICS,
                })
            except Exception as e:
                self.send_json({'ok': False, 'error': str(e)}, status=400)
            return

        # ---- 图数据 + 预测 ----
        if path.startswith('/api/graph/'):
            idx_str = path.replace('/api/graph/', '')
            try:
                idx = int(idx_str)
            except ValueError:
                self.send_error(400, 'Invalid graph index')
                return
            self.send_graph_with_prediction(idx)
            return

        # ---- 图列表 ----
        if path == '/api/graphs':
            self.send_graph_list()
            return

        # ---- 全局指标 ----
        if path == '/api/global_metrics':
            if GLOBAL_METRICS is None:
                self.send_json({'error': 'No model loaded'}, status=400)
                return
            self.send_json(GLOBAL_METRICS)
            return

        # ---- 排行 ----
        if path == '/api/ranking':
            self.send_ranking()
            return

        # 静态文件
        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == '/api/load_model':
            content_len = int(self.headers.get('Content-Length', 0))
            body = json.loads(self.rfile.read(content_len))
            model_key = body.get('model_key', '')
            try:
                load_model(model_key)
                self.send_json({
                    'ok': True,
                    'model': MODEL_REGISTRY[model_key]['name'],
                    'global_metrics': GLOBAL_METRICS,
                })
            except Exception as e:
                self.send_json({'ok': False, 'error': str(e)}, status=400)
            return
        super().do_POST()

    # ==================== API 实现 ====================

    def send_graph_list(self):
        """所有图的概览（含指标）"""
        dataset = load_dataset()
        graphs = []
        for i, g in enumerate(dataset):
            sing_prob = g.y_node.cpu().numpy().ravel()
            item = {
                'idx': i,
                'n_nodes': g.x.shape[0],
                'n_edges': g.edge_index.shape[1] // 2,
                'sing_max': float(sing_prob.max()),
                'sing_mean': float(sing_prob.mean()),
                'sing_pos': int((sing_prob > 0.5).sum()),
            }
            if PREDICTIONS and i < len(PREDICTIONS):
                item['metrics'] = PREDICTIONS[i]['metrics']
            graphs.append(item)
        self.send_json({'graphs': graphs, 'n_total': len(graphs)})

    def send_graph_with_prediction(self, idx):
        """单个图的数据 + 预测（含 GT 和 Pred 的完整节点/边数据）"""
        dataset = load_dataset()
        if idx < 0 or idx >= len(dataset):
            self.send_error(404, f'Graph {idx} out of range')
            return

        g = dataset[idx]
        x = g.x.cpu().numpy()
        edge_index = g.edge_index.cpu().numpy()
        y_node = g.y_node.cpu().numpy().ravel()
        y_edge = g.y_edge.cpu().numpy()

        N = x.shape[0]
        E = edge_index.shape[1] // 2

        # 节点
        nodes = []
        for i in range(N):
            nodes.append({
                'node_id': i,
                'x': float(x[i, 0]),
                'y': float(x[i, 1]),
                'sing_gt': float(y_node[i]),
                'm1_vx': float(x[i, 2]),
                'm1_vy': float(x[i, 3]),
                'm1_abs': float(x[i, 4]),
                'm2_vx': float(x[i, 7]),
                'm2_vy': float(x[i, 8]),
                'm2_abs': float(x[i, 9]),
            })

        # 边（正向边）
        edges = []
        for e in range(E):
            edges.append({
                'edge_id': e,
                'start_id': int(edge_index[0, e * 2]),
                'end_id': int(edge_index[1, e * 2]),
                'm1_gt': float(y_edge[e * 2, 0]) if y_edge.ndim > 1 else float(y_edge[e * 2]),
                'm2_gt': float(y_edge[e * 2, 1]) if y_edge.ndim > 1 else 0.0,
            })

        # 预测值
        pred_nodes = None
        pred_edges = None
        metrics = None
        if PREDICTIONS and idx < len(PREDICTIONS):
            p = PREDICTIONS[idx]
            pred_nodes = p['node_pred'].tolist()
            fwd = p['edge_pred'][::2]  # [E, 2]
            pred_edges = {
                'm1': fwd[:, 0].tolist(),
                'm2': fwd[:, 1].tolist(),
            }
            metrics = p['metrics']

        self.send_json({
            'idx': idx,
            'n_nodes': N,
            'n_edges': E,
            'nodes': nodes,
            'edges': edges,
            'pred_nodes': pred_nodes,
            'pred_edges': pred_edges,
            'metrics': metrics,
        })

    def send_ranking(self):
        """按 Sing Dice 排序"""
        if PREDICTIONS is None:
            self.send_json({'error': 'No predictions'}, status=400)
            return

        ranked = []
        for i, p in enumerate(PREDICTIONS):
            ranked.append({
                'idx': i,
                'sing_dice': p['metrics']['sing_dice'],
                'sing_auc': p['metrics']['sing_auc'],
                'edge_dice': p['metrics']['edge_dice'],
                'sing_mae': p['metrics']['sing_mae'],
                'sing_gt_pos': p['metrics']['sing_gt_pos'],
            })
        ranked.sort(key=lambda x: x['sing_dice'], reverse=True)
        self.send_json({'ranking': ranked, 'model': CURRENT_MODEL_KEY})

    # ==================== 通用 ====================

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Content-Length', len(body))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        if '/api/' in str(args[0]):
            print(f'  {args[0]}')


# ========================= 入口 =========================
def main():
    parser = argparse.ArgumentParser(description='Model Validation Server')
    parser.add_argument('--model', type=str, default='e10_combined',
                        help='Model key to load on startup')
    parser.add_argument('--port', type=int, default=PORT,
                        help=f'Server port (default: {PORT})')
    parser.add_argument('--list', action='store_true',
                        help='List available models and exit')
    parser.add_argument('--no-auto', action='store_true',
                        help='Skip auto-loading model on startup')
    args = parser.parse_args()

    if args.list:
        print('Available models:')
        for k, v in MODEL_REGISTRY.items():
            ckpt = os.path.join(MODEL_ROOT, v['path'])
            status = 'OK' if os.path.exists(ckpt) else 'MISSING'
            print(f'  [{status}] {k:25s} — {v["name"]}')
            print(f'          {v["description"]}')
        return

    # 预加载数据集
    print('=' * 60)
    print('  Model Validation Server')
    print('=' * 60)
    ds = load_dataset()
    print(f'  Graphs: {len(ds)} | Device: {"CUDA" if torch.cuda.is_available() else "CPU"}')

    # 自动加载默认模型
    if not args.no_auto:
        try:
            print(f'\nAuto-loading model: {args.model}')
            load_model(args.model)
        except Exception as e:
            print(f'  [WARN] Auto-load failed: {e}')
            print(f'  You can load models from the web UI.')

    # 启动
    url = f'http://localhost:{args.port}/validate_model.html'
    print(f'''
  +--------------------------------------------------+
  |   Model Validation Viewer                        |
  |   {url}   |
  +--------------------------------------------------+
  |   Models: {len(MODEL_REGISTRY):<3}  |  Current: {CURRENT_MODEL_KEY or "(none)":<25s} |
  +--------------------------------------------------+
  Press Ctrl+C to stop
''')
    server = HTTPServer(('0.0.0.0', args.port), ValidateHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nServer stopped.')


if __name__ == '__main__':
    main()
