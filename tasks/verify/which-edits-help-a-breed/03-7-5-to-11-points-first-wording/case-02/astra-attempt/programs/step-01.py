# WHY: Inspect output-weight edits and their pairwise margin signs; no network is run.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
cs = [3,8,14,10,12,6,11,5,9,2]
print("fc2 row norms", np.linalg.norm(F,axis=1))
print("fc2 bias", b)
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c][None,:]-np.delete(D,c,axis=0)
    s = np.linalg.svd(D,compute_uv=False)
    print("\nedit", j,"class",c,"norm",np.linalg.norm(D),"row norms",np.round(np.linalg.norm(D,axis=1),6))
    print("singular values",np.round(s[:10],6))
    print("margin coordinate min/max",M.min(),M.max(),"positive fraction",np.mean(M>0),"negative fraction",np.mean(M<0))
    print("target row min/max/sum",D[c].min(),D[c].max(),D[c].sum())
