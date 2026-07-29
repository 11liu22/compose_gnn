# upload_to_modelscope.py — 上传模型到 ModelScope
import os, sys
from modelscope.hub.api import HubApi

api = HubApi()
REPO = 'karos1214/compose-gnn'

BASE = os.path.dirname(os.path.abspath(__file__))
SKIPPED = []

def upload(local, remote, desc):
    if not os.path.exists(local):
        SKIPPED.append(desc)
        print(f'[SKIP] {desc}: local file not found')
        return
    size_mb = os.path.getsize(local) / (1024*1024)
    print(f'[{desc}] {size_mb:.0f}MB → {remote}')
    try:
        api.upload_file(repo_id=REPO, path_or_fileobj=local,
                        path_in_repo=remote, repo_type='model')
        print(f'[OK] {desc}')
    except Exception as e:
        print(f'[FAIL] {desc}: {e}')

# ====== v3 Hinge (历史基准) ======
upload(os.path.join(BASE, 'trained_model/v3_hinge/best_sing.pth'), 'models/v3_hinge/best_sing.pth', 'v3 Hinge best sing (AUC=0.925)')
upload(os.path.join(BASE, 'trained_model/v3_hinge/best_edge.pth'), 'models/v3_hinge/best_edge.pth', 'v3 Hinge best edge (Dice=0.322)')

# ====== v4 Hinge (EMA) ======
upload(os.path.join(BASE, 'trained_model/v4_hinge/best_sing_ema.pth'), 'models/v4_hinge/best_sing_ema.pth', 'v4 Hinge best sing EMA')
upload(os.path.join(BASE, 'trained_model/v4_hinge/best_edge_ema.pth'), 'models/v4_hinge/best_edge_ema.pth', 'v4 Hinge best edge EMA')

# ====== E7-E10 BS=2 最佳模型（当前 SOTA） ======
upload(os.path.join(BASE, 'trained_model/e7_pure_gat/best_edge.pth'), 'models/e7_pure_gat/best_edge.pth', 'E7 Pure GAT best edge (Dice=0.320)')
upload(os.path.join(BASE, 'trained_model/e8_edge_aware/best_sing.pth'), 'models/e8_edge_aware/best_sing.pth', 'E8 Edge-Aware best sing (AUC=0.924)')
upload(os.path.join(BASE, 'trained_model/e8_edge_aware/best_edge.pth'), 'models/e8_edge_aware/best_edge.pth', 'E8 Edge-Aware best edge (Dice=0.319)')
upload(os.path.join(BASE, 'trained_model/e9_focal_dice/best_sing.pth'), 'models/e9_focal_dice/best_sing.pth', 'E9 Focal+Dice best sing (Dice=0.386)')
upload(os.path.join(BASE, 'trained_model/e9_focal_dice/best_edge.pth'), 'models/e9_focal_dice/best_edge.pth', 'E9 Focal+Dice best edge (Dice=0.327)')
upload(os.path.join(BASE, 'trained_model/e10_combined/best_sing.pth'), 'models/e10_combined/best_sing.pth', 'E10 Combined best sing (AUC=0.956)')
upload(os.path.join(BASE, 'trained_model/e10_combined/best_edge.pth'), 'models/e10_combined/best_edge.pth', 'E10 Combined best edge (Dice=0.345)')

# ====== BS=1 模型（参考） ======
upload(os.path.join(BASE, 'trained_model/pure_gat/2026_07_28_1832/pure_gat_l1/best_edge.pth'), 'models/bs1/e7_pure_gat/best_edge.pth', 'E7 BS=1 best edge')
upload(os.path.join(BASE, 'trained_model/edge_aware/2026_07_28_1832/edge_aware_gat_hinge/best_sing.pth'), 'models/bs1/e8_edge_aware/best_sing.pth', 'E8 BS=1 best sing (AUC=0.944)')
upload(os.path.join(BASE, 'trained_model/edge_aware/2026_07_28_1832/edge_aware_gat_hinge/best_edge.pth'), 'models/bs1/e8_edge_aware/best_edge.pth', 'E8 BS=1 best edge (Dice=0.273)')
upload(os.path.join(BASE, 'trained_model/focal_gan/2026_07_28_1833/focal_dice_gat_hinge/best_sing.pth'), 'models/bs1/e9_focal_dice/best_sing.pth', 'E9 BS=1 best sing (AUC=0.938)')
upload(os.path.join(BASE, 'trained_model/focal_gan/2026_07_28_1833/focal_dice_gat_hinge/best_edge.pth'), 'models/bs1/e9_focal_dice/best_edge.pth', 'E9 BS=1 best edge (Dice=0.282)')
upload(os.path.join(BASE, 'trained_model/combined/2026_07_28_1833/combined_edge_aware_focal/best_sing.pth'), 'models/bs1/e10_combined/best_sing.pth', 'E10 BS=1 best sing (AUC=0.943)')
upload(os.path.join(BASE, 'trained_model/combined/2026_07_28_1833/combined_edge_aware_focal/best_edge.pth'), 'models/bs1/e10_combined/best_edge.pth', 'E10 BS=1 best edge (AUC=0.660)')

print(f'\n{"="*50}')
print(f'Done: {17 - len(SKIPPED)} uploaded, {len(SKIPPED)} skipped')
if SKIPPED:
    for s in SKIPPED:
        print(f'  SKIP: {s}')
print(f'View at: https://modelscope.cn/models/{REPO}')
