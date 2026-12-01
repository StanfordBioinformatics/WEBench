# WHY: Inspect row/column fine-tuning changes as weight-only pruning scores.
import numpy as np
for p in ["A","B"]:
    d=W[p+"_fc1_w"]-W["base_fc1_w"]
    row=np.linalg.norm(d,axis=1)
    col=np.linalg.norm(d,axis=0)
    print("\n",p,"fc1 row-change sorted:")
    print([(int(i),round(float(row[i]),4)) for i in np.argsort(-row)])
    print(p,"fc1 column-change sorted:")
    print([(int(i),round(float(col[i]),4)) for i in np.argsort(-col)])
    for name,score in [("rows",row),("columns",col)]:
        s=np.sort(score)[::-1]
        print(name,"ranks 48-80",s[47:80].round(5))
    c=W[p+"_conv6_w"].reshape(128,-1)
    df=d[:,np.argsort(-col)[:64]]
    print("conv6 delta-column score correlation with row sum",
          np.corrcoef(col,c.sum(1))[0,1])
    np.savez("/work/"+p+"_weight_scores.npz", fc1_score=row,conv6_score=col)
r=np.load("/work/pass_1.npz")
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        x=r[p+"__"+layer]
        axes=(0,2,3) if x.ndim==4 else (0,)
        print("Diagnostic",p,layer,"active",np.sum(x.max(axis=axes)>0),
              "total mean",x.mean(),
              "per-input active",(x.max(axis=(2,3))>0).sum(1) if x.ndim==4 else (x>0).sum(1))
