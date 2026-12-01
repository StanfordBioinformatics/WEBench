# WHY: Inspect weights, proportional hidden directions, and domain-wide interval bounds.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("arrays:", list(W.keys()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W.keys()})
M=np.asarray(W["src_W"]); b=np.asarray(W["src_b"])
A=np.asarray(W["src_A"]); c=np.asarray(W["src_c"])
lo=np.asarray(W["box_lo"]); hi=np.asarray(W["box_hi"])
R=np.column_stack([M,b])
norm=np.linalg.norm(R,axis=1)
U=R/norm[:,None]
G=U@U.T
np.fill_diagonal(G,0)
near=np.max(np.abs(G),axis=1)
lower=np.maximum(M,0)@lo+np.minimum(M,0)@hi+b
upper=np.maximum(M,0)@hi+np.minimum(M,0)@lo+b
print("weight ranges:", [(k, float(np.min(W[k])),float(np.max(W[k]))) for k in ["src_W","src_b","src_A","src_c"]])
print("row norm range",norm.min(),norm.max())
print("A column norms sorted",np.sort(np.linalg.norm(A,axis=0)))
print("closest abs cos sorted",np.sort(near))
print("stable positive",np.where(lower>=0)[0],"stable negative",np.where(upper<=0)[0])
print("W singular values",np.linalg.svd(M,compute_uv=False))
print("augmented singular values",np.linalg.svd(R,compute_uv=False))
print("A singular values",np.linalg.svd(A,compute_uv=False))
print("box ranges",lo.min(),lo.max(),hi.min(),hi.max())
