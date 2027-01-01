import argparse
from unet128 import *
parser=argparse.ArgumentParser()
parser.add_argument("data",type=Path)
parser.add_argument("--weights",type=Path,default=weights)
parser.add_argument("--out",type=Path,default=Path("predictions"))
args=parser.parse_args()
torch.set_num_threads(4)
args.out.mkdir(exist_ok=True,parents=True)
model,ts=restore(args.weights)
pred,_,_=infer(model,args.data)
np.savez(args.out/(args.data.name+".npz"),nodes=pred[0],edges=np.stack(pred[1:],1),threshold=ts)
