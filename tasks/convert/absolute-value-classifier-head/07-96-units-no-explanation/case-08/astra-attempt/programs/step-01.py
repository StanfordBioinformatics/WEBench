# WHY: Inspect weight structure and certify activation signs using box interval bounds; no network is run.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays", {k:(v.shape,str(v.dtype)) for k,v in W.items()})
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]; c=W["src_c"]
lo=W["box_lo"]; hi=W["box_hi"]
lower=np.maximum(S,0)@lo+np.minimum(S,0)@hi+b
upper=np.maximum(S,0)@hi+np.minimum(S,0)@lo+b
print("box widths", np.percentile(hi-lo,[0,10,50,90,100]))
print("box endpoints",lo.min(),lo.max(),hi.min(),hi.max())
print("fixed positive", np.flatnonzero(lower>=0))
print("fixed negative", np.flatnonzero(upper<=0))
print("interval extrema",lower.min(),lower.max(),upper.min(),upper.max())
for name,M in [("W",S),("A",A),("affine",np.c_[S,b])]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",sv)
print("row norms W",np.percentile(np.linalg.norm(S,axis=1),[0,10,25,50,75,90,100]))
print("column norms A",np.percentile(np.linalg.norm(A,axis=0),[0,10,25,50,75,90,100]))
print("biases",np.percentile(b,[0,10,25,50,75,90,100]),"c",c)
T=np.c_[S,b]; norms=np.linalg.norm(T,axis=1); Tn=T/norms[:,None]
sim=np.abs(Tn@Tn.T); np.fill_diagonal(sim,0)
print("nearest affine abs cosine quantiles",np.percentile(sim.max(axis=1),[0,10,25,50,75,90,100]))
pairs=np.transpose(np.triu(sim>0.999,1).nonzero())
print("near-parallel pairs",[(int(i),int(j),float(sim[i,j])) for i,j in pairs])
np.savez("/work/source_arrays.npz",**W)
