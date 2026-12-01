# WHY: Inspect weight structure and certified box bounds, without evaluating a network on any input.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
S = {k: np.asarray(W[k], dtype=np.float64) for k in
     ["src_W","src_b","src_A","src_c","box_lo","box_hi","calibration"]}
np.savez("/work/source_arrays.npz", **S)
M,b,A,c,lo,hi = (S[k] for k in ["src_W","src_b","src_A","src_c","box_lo","box_hi"])
print("shapes:", {k:v.shape for k,v in S.items()})
for k,v in S.items():
    print(k, "range", float(v.min()), float(v.max()), "norm", float(np.linalg.norm(v)))
lower = np.maximum(M,0)@lo + np.minimum(M,0)@hi + b
upper = np.maximum(M,0)@hi + np.minimum(M,0)@lo + b
print("box-stable positive/negative/crossing:",
      np.sum(lower>=0), np.sum(upper<=0), np.sum((lower<0)&(upper>0)))
print("lower bounds:", lower)
print("upper bounds:", upper)
for k,X in [("W",M),("A",A),("augmented rows",np.column_stack([M,b]))]:
    sv = np.linalg.svd(X,compute_uv=False)
    print(k, "singular values:", sv)
R = np.column_stack([M,b])
rn = np.linalg.norm(R,axis=1)
Q = R / np.maximum(rn[:,None],1e-300)
sim = np.abs(Q@Q.T)
np.fill_diagonal(sim,0)
print("row norms:", rn)
print("output-column norms:", np.linalg.norm(A,axis=0))
print("best absolute augmented-row alignments:", np.max(sim,axis=1))
print("best aligned row indices:", np.argmax(sim,axis=1))
