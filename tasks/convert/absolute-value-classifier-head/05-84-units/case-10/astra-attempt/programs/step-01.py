# WHY: Inspect weight structure and compute interval certificates over the full input box.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()))
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
lower=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
upper=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
active=np.flatnonzero(lower>=0); inactive=np.flatnonzero(upper<=0)
print("box active:", active, "box inactive:", inactive)
T=np.column_stack((S,b))
norm=np.linalg.norm(T,axis=1)
U=T/norm[:,None]
sim=U@U.T
np.fill_diagonal(sim, -np.inf)
near=sim.max(axis=1)
print("nearest cosine quantiles", np.quantile(near,[0,.1,.25,.5,.75,.9,1]))
pairs=[(float(sim[i,j]),i,j) for i in range(128) for j in range(i) if sim[i,j]>.95]
print("pairs > .95", sorted(pairs, reverse=True))
print("output column norm quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/inspection.npz", lower=lower, upper=upper, norm=norm, similarity=sim)
