# WHY: Inspect only source weights for sparsity, scale, rank, and exact redundancies.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
np.savez("/work/sources.npz", **{k:np.array(v) for k,v in W.items()})
for p in ("A","B"):
    print("\nSOURCE",p)
    for key in ("W_ih","W_hh","b_ih","b_hh","V","c"):
        a=np.asarray(W[p+"_"+key])
        print(key,a.shape,"range",a.min(),a.max(),"norm",np.linalg.norm(a),"zeros",np.sum(a==0))
    for key in ("W_ih","W_hh","V"):
        a=np.asarray(W[p+"_"+key])
        print(key,"singular values",np.round(np.linalg.svd(a,compute_uv=False),5))
    for key in ("W_ih","W_hh"):
        a=np.asarray(W[p+"_"+key]).reshape(3,64,-1)
        for g in range(3):
            print(key,"gate",g,"row norm quantiles",np.round(np.quantile(np.linalg.norm(a[g],axis=1),[0,.1,.25,.5,.75,.9,1]),6))
    print("output column norms",np.round(np.linalg.norm(W[p+"_V"],axis=0),5))
