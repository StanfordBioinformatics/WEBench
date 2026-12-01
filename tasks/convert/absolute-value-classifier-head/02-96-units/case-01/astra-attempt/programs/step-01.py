# WHY: Inspect only weights, domain bounds, and permitted feature summary statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"range",float(a.min()),float(a.max()))
np.savez("/work/source_arrays.npz",**{k:np.asarray(W[k]) for k in W})
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
T=np.column_stack([S,b])
r=np.linalg.norm(T,axis=1); U=T/r[:,None]
cos=U@U.T
np.fill_diagonal(cos,0)
idx=np.argsort(-np.max(np.abs(cos),axis=1))
print("row norms",np.round(np.quantile(r,[0,.1,.25,.5,.75,.9,1]),6))
print("output col norms",np.round(np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]),6))
print("closest incoming alignment per unit: unit, neighbor, cos, incoming_norm, invariant_out_norm")
for i in idx:
    j=np.argmax(np.abs(cos[i]))
    print(i,j,round(cos[i,j],8),round(r[i],5),round(r[i]*np.linalg.norm(A[:,i]),5))
lo=W["box_lo"]; hi=W["box_hi"]
lower=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
upper=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("fixed positive box units:",np.where(lower>=0)[0])
print("fixed negative box units:",np.where(upper<=0)[0])
print("box preactivation lower/upper ranges",np.quantile(lower,[0,.25,.5,.75,1]),np.quantile(upper,[0,.25,.5,.75,1]))
X=W["calibration"]
mu=X.mean(axis=0); cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/summary.npz",mu=mu,cov=cov)
print("summary mean norm",np.linalg.norm(mu),"cov trace",np.trace(cov),"cov eig quantiles",np.quantile(np.linalg.eigvalsh(cov),[0,.25,.5,.75,1]))
