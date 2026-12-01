# WHY: Inspect only weights, domain bounds, and permitted input summary statistics.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
S = {k: np.asarray(W[k], dtype=np.float64) for k in
     ["src_W","src_b","src_A","src_c","box_lo","box_hi","calibration"]}
np.savez("/work/data.npz", **S)
w,b,a,c = (S[k] for k in ["src_W","src_b","src_A","src_c"])
lo,hi = S["box_lo"],S["box_hi"]
mu = S["calibration"].mean(axis=0)
cov = np.cov(S["calibration"],rowvar=False,bias=True)
np.savez("/work/stats.npz",mean=mu,cov=cov)
r = np.concatenate([w,b[:,None]],axis=1)
norm = np.linalg.norm(r,axis=1)
u=r/norm[:,None]
cos = u@u.T
np.fill_diagonal(cos,0)
lower=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
upper=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
print("Weight shapes:", {k:v.shape for k,v in S.items()})
print("row norm range",norm.min(),norm.max())
print("output column norm quantiles",np.quantile(np.linalg.norm(a,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("box range",lo.min(),lo.max(),hi.min(),hi.max())
print("always active",np.where(lower>=0)[0], "inactive",np.where(upper<=0)[0])
pairs=sorted([(cos[i,j],i,j) for i in range(128) for j in range(i)],reverse=True)
print("closest row pairs:")
for co,i,j in pairs[:70]:
    print(i,j,"cos",round(co,9),"output_norms",np.round(np.linalg.norm(a[:,[i,j]],axis=0),5))
print("output singular values",np.linalg.svd(a,compute_uv=False))
print("affine singular values",np.linalg.svd(a@w,compute_uv=False))
