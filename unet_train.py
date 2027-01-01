from unet_data import *
def load(i):
    x,loc,indices=features(data_root/f"ljl{i}")
    return x,labels(data_root,i,loc,indices)[0]
def dice(p,y):
    return (2*(p*y).sum((-1,-2))+1)/(p.sum((-1,-2))+y.sum((-1,-2))+1)
def train():
    x,y=map(torch.stack,zip(*(load(i) for i in ids[:216])))
    data=x
    assert torch.isfinite(data).all()
    model=UNet()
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
                torch.save(dict(weights=model.state_dict(),threshold=ths[idx],epoch=epoch+1),out/'trained.pt')

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("--out",type=Path,default=Path("runs"))
    args=parser.parse_args()
    data_root,out=args.data,args.out
    out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    train()
