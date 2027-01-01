from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.spatial import cKDTree
from torch_geometric.data import Data
from models.gan_models import GeneratorGNN,GeneratorGNNv4
from build_graph_dataset_continuous import remove_z_and_normalize,read_merged_graph
from train_combined_gan import compute_metrics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent
out=base/'refine_cache'
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
def graph(i):
    name=f'ljl{i}'
    p=base/'1224'/name
    a,b=[p/f'{name}_merged_{kind}.csv' for kind in ('nodes','edges')]
    n,e=pd.read_csv(a),pd.read_csv(b)
    cols=[n.x,n.y,n.z]
    for m in ('m1_','m2_'):
        cols.extend(n[m+k].replace('/',0).fillna(0) for k in ('vx','vy','abs'))
        cols.extend(n[m+'type'].str.strip()==s for s in ('+t','-c'))
    x=np.array(cols,dtype='float32').T.copy()
    uv=pd.Index(n.node_id).get_indexer(e[['start_id','end_id']].values.flatten()).reshape(-1,2)
    assert uv.min()>=0 and np.isfinite(x).all()
    d=Data(x=torch.tensor(x),edge_index=torch.tensor(np.stack([uv,uv[:,::-1]],1).reshape(-1,2).T.copy(),dtype=torch.long))
    m=dict(coords=x[:,:2].copy(),edge_midpoints=x[uv,:2].mean(1),sing_seeds=np.flatnonzero(n.is_singularity==1),m1_seeds=np.flatnonzero(e.is_psl_1==1),m2_seeds=np.flatnonzero(e.is_psl_2==1))
    if i in (1,240):
        ref,meta=read_merged_graph(a,b)
        assert torch.equal(d.x,ref.x) and torch.equal(d.edge_index,ref.edge_index)
        for k in m:np.testing.assert_allclose(m[k],meta[k])
    return d,m
def target(x,idx):
    assert len(idx)>0
    dist=cKDTree(x[idx]).query(x)[0]
    return np.exp(-dist**2/(2*.05**2)).astype('float32')
torch.serialization.add_safe_globals([np._core.multiarray.scalar,np.dtype,np.dtypes.Float64DType,np.dtypes.Float32DType])
models={}
for version,cls in [('v3',GeneratorGNN),('v4',GeneratorGNNv4)]:
    for path in sorted((base/'models'/(version+'_hinge')).glob('best*.pth')):
        tag=version+'_'+path.stem
        obj=torch.load(path,map_location='cpu',weights_only=True)
        model=cls()
        model.load_state_dict(obj['generator'],strict=True)
        models[tag]=model.eval()
        print(tag,obj['epoch'])
print('Reading 240 graphs')
ds,ms=zip(*(graph(i) for i in range(1,241)))
ds,ms=remove_z_and_normalize(ds,ms)
rows=[]
with torch.inference_mode():
    for i,(d,m) in enumerate(zip(ds,ms),1):
        xy,mid=m['coords'],m['edge_midpoints']
        t=[target(xy,m['sing_seeds'])]+[target(mid,m[k+'_seeds']) for k in ('m1','m2')]
        yn=torch.tensor(t[0][:,None]);ye=torch.tensor(np.stack(t[1:],1).repeat(2,0))
        save={}
        for tag,model in models.items():
            n,e=model(d)[:2]
            assert n.shape==yn.shape and e.shape==ye.shape and torch.isfinite(n).all() and torch.isfinite(e).all()
            r=compute_metrics(n,e,yn,ye)
            r['peak_distance']=float(np.linalg.norm(xy[n.argmax().item()]-xy[m['sing_seeds']],axis=1).min())
            rows.append(dict(case=f'ljl{i}',model=tag,**r))
            p=[n.numpy().ravel(),*e.numpy().reshape(-1,2,2).mean(1).T]
            save[tag+'_nodes']=p[0];save[tag+'_edges']=np.stack(p[1:],1)
        np.savez(out/f'ljl{i}.npz',**save)
        if i%10==0:
            print(i)
