# WHY: Inspect weight structure and redundancy after algebraically folding batch normalization.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W), list(W.keys()))
D = {k: np.asarray(v, dtype=np.float64) for k,v in W.items()}
np.savez("/work/source_weights.npz", **D)
s = D["bn6_gamma"]/np.sqrt(D["bn6_var"]+1e-5)
A = (D["conv6_w"]*s[:,None,None,None]).reshape(128,-1)
b = D["bn6_beta"]+s*(D["conv6_b"]-D["bn6_mean"])
F = D["fc1_w"]
for name,v in [("scale",s),("folded bias",b),("row norm",np.linalg.norm(A,axis=1)),("fc1 column norm",np.linalg.norm(F,axis=0))]:
    print(name, "quantiles",np.quantile(v,[0,.1,.25,.5,.75,.9,1]))
for name,M in [("conv6",A),("affine conv6",np.c_[A,b]),("fc1",F)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",np.round(sv,5))
C=A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
np.fill_diagonal(C,-2)
print("max positive cosine quantiles",np.quantile(C.max(1),[0,.1,.25,.5,.75,.9,1]))
print("top cosine pairs")
for p in np.argsort(C.ravel())[-24:][::-1]:
    i,j=np.unravel_index(p,C.shape)
    if i<j: print(i,j,C[i,j], b[i],b[j])
