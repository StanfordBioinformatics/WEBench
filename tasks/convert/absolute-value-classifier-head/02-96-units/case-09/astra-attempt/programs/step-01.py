# WHY: Inspect weight geometry and rigorous box bounds to plan a weight-only ReLU-to-absolute-value conversion.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays", {k: (np.shape(W[k]), str(np.asarray(W[k]).dtype)) for k in
                 ["src_W","src_b","src_A","src_c","box_lo","box_hi","calibration"]})
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
c=np.asarray(W["src_c"]); lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
T=np.column_stack([S,b])
r=np.linalg.norm(T,axis=1)
U=T/r[:,None]
G=U@U.T
np.fill_diagonal(G,0)
dist=np.sqrt(np.maximum(0,2-2*np.abs(G)))
nn=np.argmin(dist,axis=1)
print("row norm range",r.min(),r.max())
print("output column norm quantiles",np.quantile(np.linalg.norm(A,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("nearest unsigned normalized-row distance quantiles",
      np.quantile(dist[np.arange(128),nn],[0,.1,.25,.5,.75,.9,1]))
pairs=sorted((dist[i,j],i,j,G[i,j]) for i in range(128) for j in range(i))
print("closest 65 pairs:")
for p in pairs[:65]: print(p)
lower=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
upper=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box fixed positive",np.where(lower>=0)[0].tolist())
print("box fixed negative",np.where(upper<=0)[0].tolist())
print("A singular values",np.linalg.svd(A,compute_uv=False))
print("feature box coordinate range",float(lo.min()),float(hi.max()))
np.savez("/work/source_arrays.npz",S=S,b=b,A=A,c=c,lo=lo,hi=hi)
