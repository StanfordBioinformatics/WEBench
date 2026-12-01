# WHY: Inspect only weights and data summary statistics to identify algebraic redundancy.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    x=np.asarray(W[k])
    print(k,x.shape,x.dtype,"range",float(x.min()),float(x.max()))
np.savez("/work/source_arrays.npz",**{k:np.asarray(W[k]) for k in W})
w=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); a=np.asarray(W["src_A"])
T=np.column_stack((w,b))
tn=np.linalg.norm(T,axis=1); an=np.linalg.norm(a,axis=0)
U=T/tn[:,None]
sim=U@U.T
np.fill_diagonal(sim,0)
print("incoming norm quantiles",np.quantile(tn,[0,.1,.25,.5,.75,.9,1]))
print("outgoing norm quantiles",np.quantile(an,[0,.1,.25,.5,.75,.9,1]))
print("nearest abs cosine quantiles",np.quantile(np.max(np.abs(sim),axis=1),[0,.1,.25,.5,.75,.9,1]))
pairs=sorted([(abs(sim[i,j]),sim[i,j],i,j) for i in range(128) for j in range(i)],reverse=True)
print("top pairs",pairs[:65])
