import argparse
from unet128 import *
parser=argparse.ArgumentParser()
parser.add_argument("data",type=Path)
parser.add_argument("--weights",type=Path,default=weights)
parser.add_argument("--out",type=Path,default=Path("predictions"))
from unet_data import labels,ids
parser.add_argument("--extra",action="store_true")
args=parser.parse_args()
torch.set_num_threads(4)
args.out.mkdir(exist_ok=True,parents=True)
model,ts=restore(args.weights)
rows=[]
for i in (range(241,245) if args.extra else ids[216:]):
    group="extra" if args.extra else "test"
    pred,loc,idx=infer(model,args.data/f"ljl{i}")
    np.savez(args.out/f"ljl{i}.npz",nodes=pred[0],edges=np.stack(pred[1:],1))
    _,raw,peaks=labels(args.data,i,loc,idx)
    masks=[a>b for a,b in zip(pred,ts)]
    def dc(y,z):return 2*(y&z).sum()/(y.sum()+z.sum()+1e-8)
    r=dict(case=f'ljl{i}',group=group,grid=S,channels=C)
    for k,y,z in zip(['sing','m1','m2'],raw,masks):r[k]=dc(y,z)
    r['edge']=dc(np.concatenate(raw[1:]),np.concatenate(masks[1:]))
    r['distance']=np.linalg.norm(loc[0][peaks]-loc[0][pred[0].argmax()],axis=1).min()
    r['hit']=r['distance']<=.05
    rows.append(r)
df=pd.DataFrame(rows)
df.to_csv(args.out/(group+'.csv'),index=False)
print(df.groupby('group').mean(numeric_only=True).to_string())
