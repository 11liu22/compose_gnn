from unet128 import *
import argparse
ids=np.random.default_rng(42).permutation(np.arange(1,241))
def labels(root,i,loc,indices):
    p=root/f'ljl{i}'
    n,e=[pd.read_csv(p/f'ljl{i}_merged_{k}.csv') for k in ('nodes','edges')]
    ix,ie,_=indices
    masks=[n.is_singularity,e.is_psl_1,e.is_psl_2]
    y=[];raw=[]
    for x,m,j,q in zip(loc,masks,[ix,ie,ie],[99,84,84]):
        dist=cKDTree(x[m==1]).query(x)[0]
        a=dist<np.percentile(dist,100-q)
        y.append(a[j]);raw.append(a)
    return torch.tensor(np.stack(y).reshape(3,S,S),dtype=torch.float32),raw,n.is_singularity.values==1
