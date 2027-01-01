from refine import *
ck=torch.load((out/'refine.pt') if (out/'refine.pt').exists() else root/'refine.pt',weights_only=True,map_location='cpu')
model=Refine()
model.load_state_dict(ck['weights']);model.eval()
th=ck['threshold'].numpy()
print(ck['epoch'],th)
rows=[]
def score(y,p,b):
    return 2*(y&b).sum()/(y.sum()+b.sum()+1e-8),roc_auc_score(y,p)
with torch.no_grad():
    for i in ids[216:]:
        data,(loc,raw,old)=load(i)
        data_idx=pd.read_csv(root/"1224"/f"ljl{i}"/f"ljl{i}_merged_nodes.csv").is_singularity.values==1
        prob=model(data[None,:18]).sigmoid()
        pred=[nn.functional.grid_sample(prob[:,j:j+1],torch.tensor(2*x-1,dtype=torch.float32)[None,None],align_corners=True).flatten().numpy() for j,x in enumerate(loc)]
        np.savez(out/f'ljl{i}.npz',nodes=pred[0],edges=np.stack(pred[1:],1))
        for tag,ps in zip(tags+['refine'],old+[pred]):
            ts=th if tag=='refine' else [.5]*3
            row=dict(case=f'ljl{i}',model=tag)
            for k,y,p,t in zip(['sing','m1','m2','edge'],raw+[np.concatenate(raw[1:])],list(ps)+[np.concatenate(ps[1:])],list(ts)+[np.repeat(ts[1:],len(ps[1]))]):
                row[k+'_dice'],row[k+'_auc']=score(y,p,p>t)
            row['hit']=np.linalg.norm(loc[0][raw[0]]-loc[0][ps[0].argmax()],axis=1).min()<=.05
            row['peak_hit']=np.linalg.norm(loc[0][data_idx]-loc[0][ps[0].argmax()],axis=1).min()<=.05
            rows.append(row)
        fig,axes=plt.subplots(3,3,figsize=(9,9),layout='constrained')
        for a,(title,vals) in enumerate([('Target mask',raw),('V4 baseline',[old[3][0],*old[2][1:]]),('Refined',pred)]):
            for j,(x,v) in enumerate(zip(loc,vals)):
                ax=axes[a,j];ax.scatter(*x.T,c=v,s=5 if j==0 else 2,vmin=0,vmax=1,cmap='inferno',linewidths=0)
                ax.set_aspect('equal');ax.axis('off');ax.set_title(title+' / '+['Singularity','M1','M2'][j])
        fig.suptitle(f'ljl{i}');fig.savefig(out/f'ljl{i}.png',dpi=110);plt.close(fig)
df=pd.DataFrame(rows).drop(columns='hit')
df.to_csv(out/'metrics.csv',index=False)
s=df.groupby('model').mean(numeric_only=True)
print(s.to_string());s.to_csv(out/'summary.csv')
html='<meta charset=utf-8><style>body{max-width:960px;margin:auto;font:16px/1.7 sans-serif}td,th{padding:5px}img{width:100%}</style><h1>旧模型优化对照 · 24 组留出测试</h1>'+s.round(3).to_html()+'<p>从上至下为标注区域、旧版 V4 预测、优化预测。旧版奇异点使用 best_sing，线使用 best_edge。左右依次为奇异点、M1、M2。亮度代表预测概率。峰值命中按板宽 5% 计算。</p>'+''.join(f'<img loading=lazy src="ljl{i}.png">' for i in ids[216:])
(out/'index.html').write_text(html,encoding='utf8')

