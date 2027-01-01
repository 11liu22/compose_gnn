from pathlib import Path
import numpy as np,pandas as pd,torch,torch.nn as nn
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
out=root/'refine_results'
out.mkdir(exist_ok=True)
torch.set_num_threads(4)
torch.manual_seed(42)
rng=np.random.default_rng(42)
ids=rng.permutation(np.arange(1,241))
if __name__=='__main__': np.savetxt(out/'split.txt',ids,fmt='%d')
tags=['v3_best_edge','v3_best_sing','v4_best_edge_ema','v4_best_sing_ema']
S=64
grid=np.indices((S,S))[::-1].reshape(2,-1).T/(S-1)
def load(i):
    name=f'ljl{i}'
    p=root/'1224'/name
    n,e=[pd.read_csv(p/f'{name}_merged_{k}.csv') for k in ('nodes','edges')]
    xy=n[['x','y']].values
    xy=(xy-xy.min(0))/np.ptp(xy,axis=0)
    mid=xy[pd.Index(n.node_id).get_indexer(e[['start_id','end_id']].values.flatten())].reshape(-1,2,2).mean(1)
    ix=cKDTree(xy).query(grid)[1]
    ie=cKDTree(mid).query(grid)[1]
    with np.load(root/'refine_cache'/f'{name}.npz') as f:
        old=[(f[t+'_nodes'],*f[t+'_edges'].T) for t in tags]
    xs=[v[j] for a in old for v,j in zip(a,[ix,ie,ie])]
    for k in ['m1','m2']:
        u,v,w=n[[k+'_vx',k+'_vy',k+'_abs']].replace('/',0).fillna(0).values[ix].astype(float).T
        xs.extend([u*u-v*v,2*u*v,np.log1p(w*100)])
    loc=[xy,mid,mid]
    masks=[n.is_singularity,e.is_psl_1,e.is_psl_2]
    y=[];raw=[]
    for x,m,j,q in zip(loc,masks,[ix,ie,ie],[99,84,84]):
        dist=cKDTree(x[m==1]).query(x)[0]
        a=dist<np.percentile(dist,100-q)
        y.append(a[j]);raw.append(a)
    return torch.tensor(np.stack(xs+y).reshape(-1,S,S),dtype=torch.float32),(loc,raw,old)
class Block(nn.Sequential):
    def __init__(self,a,b):
        super().__init__(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.SiLU())
class Refine(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=Block(18,16);self.b=Block(16,32);self.c=Block(32,48)
        self.d=Block(80,24);self.e=Block(40,16);self.head=nn.Conv2d(16,3,1)
    def forward(self,x):
        pool=nn.functional.max_pool2d
        def join(x,y):return torch.cat([nn.functional.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False),y],1)
        a=self.a(x);b=self.b(pool(a,2));c=self.c(pool(b,2))
        return self.head(self.e(join(self.d(join(c,b)),a)))
def dice(p,y):
    return (2*(p*y).sum((-1,-2))+1)/(p.sum((-1,-2))+y.sum((-1,-2))+1)
def train():
    data=torch.stack([load(i)[0] for i in ids[:216]])
    x,y=data[:,:18],data[:,18:]
    assert torch.isfinite(data).all()
    model=Refine()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,35)
    best=-1
    for epoch in range(35):
        model.train()
        for idx in torch.randperm(192).split(8):
            z=model(x[idx]);t=y[idx]
            loss=1-dice(z.sigmoid(),t).mean()+.35*nn.functional.binary_cross_entropy_with_logits(z,t,pos_weight=torch.tensor([15.,3.,3.])[:,None,None])
            opt.zero_grad();loss.backward();opt.step()
        sched.step()
        with torch.no_grad():
            pred=model.eval()(x[192:]).sigmoid()
            ths=torch.arange(.1,.96,.05)
            scores=torch.stack([dice((pred>t).float(),y[192:]).mean(0) for t in ths])
            val,idx=scores.max(0)
            print(epoch+1,val.tolist())
            if val.mean()>best:
                best=val.mean()
                torch.save(dict(weights=model.state_dict(),threshold=ths[idx],epoch=epoch+1),out/'refine.pt')
if __name__=='__main__':train()
