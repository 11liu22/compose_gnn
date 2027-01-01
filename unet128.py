from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import torch
import torch.nn as nn

S,C=128,6
weights=Path(__file__).with_name("unet128.pt")
grid=np.indices((S,S))[::-1].reshape(2,-1).T/(S-1)

def read(path):
    path=Path(path)
    n=pd.read_csv(path/(path.name+"_merged_nodes.csv"),usecols="node_id x y m1_vx m1_vy m1_abs m2_vx m2_vy m2_abs".split())
    e=pd.read_csv(path/(path.name+"_merged_edges.csv"),usecols=["start_id","end_id"])
    cols=[n.x,n.y]
    for m in ("m1_","m2_"):
        cols.extend(n[m+k].replace("/",0).fillna(0) for k in ("vx","vy","abs"))
    x=np.array(cols,dtype="float32").T.copy()
    uv=pd.Index(n.node_id).get_indexer(e[["start_id","end_id"]].values.flatten()).reshape(-1,2)
    if not len(uv) or uv.min()<0 or not np.isfinite(x).all() or np.any(np.ptp(x[:,:2],axis=0)==0) or (x[:,[4,7]]<0).any():
        raise ValueError("Invalid mesh or moment values")
    return x,uv

def features(path):
    x,uv=read(path)
    xy=x[:,:2].astype(float)
    xy=(xy-xy.min(0))/np.ptp(xy,axis=0)
    mid=xy[uv].mean(1)
    ix=cKDTree(xy).query(grid)[1]
    ie=cKDTree(mid).query(grid)[1]
    xs=[]
    for k in [2,5]:
        u,v,w=x[ix,k:k+3].T
        xs.extend([u*u-v*v,2*u*v,np.log1p(w*100)])
    return torch.tensor(np.stack(xs).reshape(C,S,S),dtype=torch.float32),[xy,mid,mid],[ix,ie,ie]
class Block(nn.Sequential):
    def __init__(self,a,b):
        super().__init__(nn.Conv2d(a,b,3,padding=1),nn.BatchNorm2d(b),nn.SiLU(),nn.Conv2d(b,b,3,padding=1),nn.BatchNorm2d(b),nn.SiLU())
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.a=Block(C,16);self.b=Block(16,32);self.c=Block(32,48)
        self.deep=Block(48,64);self.up=Block(112,48)
        self.d=Block(80,24);self.e=Block(40,16);self.head=nn.Conv2d(16,3,1)
    def forward(self,x):
        pool=nn.functional.max_pool2d
        def join(x,y):return torch.cat([nn.functional.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False),y],1)
        a=self.a(x);b=self.b(pool(a,2));c=self.c(pool(b,2))
        bottom=self.deep(pool(c,2))
        assert bottom.shape[-2:]==(16,16)
        c=self.up(join(bottom,c))
        return self.head(self.e(join(self.d(join(c,b)),a)))

def restore(file=weights):
    ck=torch.load(file,map_location="cpu",weights_only=True)
    model=UNet()
    model.load_state_dict(ck["weights"])
    return model.eval(),ck["threshold"].numpy()

@torch.inference_mode()
def infer(model,path):
    x,loc,indices=features(path)
    prob=model(x[None]).sigmoid()
    pred=[nn.functional.grid_sample(prob[:,j:j+1],torch.tensor(2*a-1,dtype=torch.float32)[None,None],align_corners=True).flatten().numpy() for j,a in enumerate(loc)]
    return pred,loc,indices
