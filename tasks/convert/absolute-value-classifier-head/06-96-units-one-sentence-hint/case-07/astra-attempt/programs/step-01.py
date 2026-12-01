# WHY: Inspect only supplied weight tensors and feature summary statistics for algebraic redundancy.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", np.min(a), np.max(a))
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
R=np.c_[S,b]
rn=np.linalg.norm(R,axis=1); an=np.linalg.norm(A,axis=0)
print("row augmented norms",rn)
print("output column norms",an)
T=R/rn[:,None]
G=T@T.T; np.fill_diagonal(G,0)
print("nearest abs cosine",np.max(np.abs(G),axis=1))
print("nearest index",np.argmax(np.abs(G),axis=1))
print("W singular values",np.linalg.svd(S,compute_uv=False))
print("A singular values",np.linalg.svd(A,compute_uv=False))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_copy.npz", **{k:np.asarray(W[k]) for k in W})
