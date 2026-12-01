# WHY: Inspect weight structure and exact box bounds to design an algebraic conversion.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays", [(k, np.asarray(W[k]).shape) for k in
                 ["src_W","src_b","src_A","src_c","box_lo","box_hi","calibration"]])
w,b,a,c,lo,hi = [np.asarray(W[k]) for k in
                  ["src_W","src_b","src_A","src_c","box_lo","box_hi"]]
r=np.linalg.norm(w,axis=1)
an=np.linalg.norm(a,axis=0)
lower=np.maximum(w,0)@lo+np.minimum(w,0)@hi+b
upper=np.maximum(w,0)@hi+np.minimum(w,0)@lo+b
u=np.c_[w,b]
un=np.linalg.norm(u,axis=1)
g=(u/un[:,None])@(u/un[:,None]).T
np.fill_diagonal(g,0)
print("W row norms",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("A column norms",np.quantile(an,[0,.1,.25,.5,.75,.9,1]))
print("bias",np.quantile(b,[0,.1,.5,.9,1]))
print("box ranges",np.quantile(lo,[0,.5,1]),np.quantile(hi,[0,.5,1]))
print("box sign-stable",int(np.sum(lower>=0)),int(np.sum(upper<=0)))
print("max abs row cosine quantiles",np.quantile(np.max(abs(g),axis=1),[0,.25,.5,.75,.9,1]))
pairs=np.argwhere(np.triu(abs(g),1)>.999)
print("near collinear pairs",[(int(i),int(j),float(g[i,j])) for i,j in pairs])
print("W singular values",np.linalg.svd(w,compute_uv=False))
print("A singular values",np.linalg.svd(a,compute_uv=False))
np.savez("/work/inspection.npz",lower=lower,upper=upper)
