# WHY: Inspect weights, affine-form alignment, and box bounds without running a network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
T=np.column_stack([S,b])
norm=np.linalg.norm(T,axis=1)
U=T/norm[:,None]
corr=U@U.T
np.fill_diagonal(corr,0)
best=np.max(np.abs(corr),axis=1)
p=np.argmax(np.abs(corr),axis=1)
lower=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
upper=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("weight ranges",[(k, W[k].shape, float(np.min(W[k])),float(np.max(W[k]))) for k in W])
print("affine norm quantiles",np.quantile(norm,[0,.1,.5,.9,1]))
print("A column norm quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.5,.9,1]))
print("nearest abs cosine quantiles",np.quantile(best,[0,.1,.25,.5,.75,.9,1]))
print("stable box units",np.where(lower>=0)[0],np.where(upper<=0)[0])
print("S singular values",np.linalg.svd(S,compute_uv=False))
print("best pairs (i,j,cosine,output-norm)")
for i in range(128):
    if p[i]>i:
        print(i,int(p[i]),float(corr[i,p[i]]),float(np.linalg.norm(A[:,i])))
np.savez("/work/inspection.npz",lower=lower,upper=upper,norm=norm,corr=corr)
