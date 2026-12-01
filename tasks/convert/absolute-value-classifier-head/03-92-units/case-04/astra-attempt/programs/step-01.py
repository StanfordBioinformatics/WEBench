# WHY: Inspect supplied weight arrays and data summaries; no network is evaluated.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/supplied.npz", **{k:np.asarray(W[k]) for k in W})
w=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
u=np.c_[w,b]
s=np.linalg.norm(u,axis=1)
un=u/s[:,None]
dist=np.sqrt(np.maximum(0,2-2*np.clip(un@un.T,-1,1)))
np.fill_diagonal(dist,np.inf)
order=np.argsort(dist.min(axis=1))
print("incoming augmented norms quantiles",np.quantile(s,[0,.1,.25,.5,.75,.9,1]))
print("outgoing normalized norms",np.quantile(np.linalg.norm(A*s[None,:],axis=0),[0,.1,.25,.5,.75,.9,1]))
print("nearest normalized incoming distances:",np.round(dist.min(axis=1)[order],6))
print("closest pairs")
for i in order[:70]:
    j=np.argmin(dist[i])
    print(int(i),int(j),float(dist[i,j]),"scales",s[i],s[j],
          "outnorms",np.linalg.norm(A[:,i]*s[i]),np.linalg.norm(A[:,j]*s[j]))
