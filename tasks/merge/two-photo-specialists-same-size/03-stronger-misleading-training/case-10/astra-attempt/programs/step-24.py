# WHY: Diagnose shared preactivation patterns from EXECUTE; no coefficients are fitted and no candidate is scored.
import numpy as np
from scipy.sparse.csgraph import connected_components
Z=np.load("/work/source_weights.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for p in ["A","B"]:
    for layer in ["conv6","fc1"]:
        if layer=="conv6":
            x=np.concatenate([np.load(f"/work/pass_{i}.npz")[f"pre6_{p}__conv6"] for i in [10,11]])
            assert x.min()>0
            x=(x-64).transpose(1,0,2,3).reshape(128,-1)
        else:
            x=np.concatenate([np.load(f"/work/pass_{i}.npz")[f"probe_{p}__fc1"] for i in range(2,10)]).T-64
        corr=np.corrcoef(x)
        np.fill_diagonal(corr,-1)
        near=corr.max(1)
        print("\n",p,layer,"nearest preactivation correlation quantiles",
              np.quantile(near,[0,.1,.25,.5,.75,.9,1]))
        for thresh in [.9,.95,.98,.99]:
            n,lab=connected_components(corr>thresh,directed=False)
            groups=[np.flatnonzero(lab==k) for k in range(n)]
            groups=sorted(groups,key=len,reverse=True)
            print("threshold",thresh,"largest component sizes",[len(g) for g in groups[:8]])
            if thresh==.95:
                for g in groups[:3]:
                    if len(g)>4:
                        w=Z[p+"_"+layer+"_w"].reshape(128,-1)[g]
                        cs=w@w.T/(np.linalg.norm(w,axis=1)[:,None]*np.linalg.norm(w,axis=1)[None,:])
                        print("indices",g)
                        print("means range",x[g].mean(1).min(),x[g].mean(1).max(),
                              "pair weight cosine median",np.median(cs[np.triu_indices(len(g),1)]))
        print("largest 12 correlation pairs")
        i,j=np.triu_indices(128,1); ix=np.argsort(corr[i,j])[-12:]
        print(np.stack([i[ix],j[ix],corr[i[ix],j[ix]]],axis=1))
