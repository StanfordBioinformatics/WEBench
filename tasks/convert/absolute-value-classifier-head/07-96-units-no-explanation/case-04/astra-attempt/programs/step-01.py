# WHY: Inspect supplied weights and certify sign-stable units using interval bounds over the input box.
import numpy as np
from pathlib import Path
print("arrays:", list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, a.dtype, "range", float(np.min(a)), float(np.max(a)))
S, b, A, c = (W[k] for k in ("src_W", "src_b", "src_A", "src_c"))
lo, hi = W["box_lo"], W["box_hi"]
lower = np.maximum(S,0)@lo + np.minimum(S,0)@hi + b
upper = np.maximum(S,0)@hi + np.minimum(S,0)@lo + b
print("box stable active:", np.flatnonzero(lower >= 0))
print("box stable inactive:", np.flatnonzero(upper <= 0))
print("row norms W:", np.round(np.linalg.norm(S,axis=1),5))
print("column norms A:", np.round(np.linalg.norm(A,axis=0),5))
B = np.column_stack((S,b))
norms = np.linalg.norm(B,axis=1)
Bn = B/np.maximum(norms[:,None],1e-300)
G = np.abs(Bn@Bn.T)
np.fill_diagonal(G,0)
pairs = sorted(((G[i,j],i,j) for i in range(128) for j in range(i)), reverse=True)
print("top 55 augmented-row alignments:", pairs[:55])
print("singular values W:", np.linalg.svd(S, compute_uv=False))
print("singular values A:", np.linalg.svd(A, compute_uv=False))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/inspection.npz", lower=lower,upper=upper)
