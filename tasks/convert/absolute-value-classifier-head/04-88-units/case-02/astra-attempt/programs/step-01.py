# WHY: Inspect weights, domain bounds, and scale-invariant unit similarities; no network evaluations.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Available arrays:", list(W.keys()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in
    ["src_W","src_b","src_A","src_c","box_lo","box_hi","calibration"]})
B=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
X=np.asarray(W["calibration"])
mu=X.mean(axis=0)
cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/data_stats.npz", mean=mu, cov=cov)
lb=np.maximum(B,0)@lo+np.minimum(B,0)@hi+b
ub=np.maximum(B,0)@hi+np.minimum(B,0)@lo+b
print("Box limits:", lo.min(),lo.max(),hi.min(),hi.max())
print("Feature mean norm and covariance trace:",np.linalg.norm(mu),np.trace(cov))
print("Always positive:",np.where(lb>=0)[0].tolist())
print("Always negative:",np.where(ub<=0)[0].tolist())
for name,z in [("W row norm",np.linalg.norm(B,axis=1)),("bias",b),
               ("A column norm",np.linalg.norm(A,axis=0)),("lower bound",lb),("upper bound",ub)]:
    print(name,np.quantile(z,[0,.1,.25,.5,.75,.9,1]))
T=np.column_stack((B,b))
norm=np.linalg.norm(T,axis=1)
U=T/norm[:,None]
cos=U@U.T
np.fill_diagonal(cos,0)
pairs=sorted([(abs(cos[i,j]),cos[i,j],i,j) for i in range(128) for j in range(i)])
print("Closest 65 pairs (absolute cosine, signed cosine, indices):")
for p in pairs[-65:][::-1]: print(p)
print("A singular values:",np.linalg.svd(A,compute_uv=False))
print("AW singular values:",np.linalg.svd(A@B,compute_uv=False))
