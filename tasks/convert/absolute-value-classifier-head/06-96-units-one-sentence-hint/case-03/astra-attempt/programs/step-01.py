# WHY: Inspect supplied weights and compute weight-only alignment and certified box bounds.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("keys", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()))
S = np.asarray(W["src_W"])
b = np.asarray(W["src_b"])
A = np.asarray(W["src_A"])
lo = np.asarray(W["box_lo"]); hi = np.asarray(W["box_hi"])
lb = np.maximum(S,0) @ lo + np.minimum(S,0) @ hi + b
ub = np.maximum(S,0) @ hi + np.minimum(S,0) @ lo + b
print("box-stable positive", np.flatnonzero(lb >= 0))
print("box-stable negative", np.flatnonzero(ub <= 0))
T = np.column_stack([S,b])
norm = np.linalg.norm(T,axis=1)
U = T / norm[:,None]
G = U @ U.T
np.fill_diagonal(G,0)
nn = np.argmax(abs(G),axis=1)
err = np.sqrt(np.maximum(0, 2-2*abs(G[np.arange(128),nn])))
print("nearest unoriented row distances sorted:", np.sort(err))
print("outgoing column norm range", np.min(np.linalg.norm(A,axis=0)), np.max(np.linalg.norm(A,axis=0)))
print("singular values src_W",np.linalg.svd(S,compute_uv=False))
np.savez("/work/inspection.npz",lb=lb,ub=ub,T=T,norm=norm,U=U,G=G,nn=nn,err=err)
