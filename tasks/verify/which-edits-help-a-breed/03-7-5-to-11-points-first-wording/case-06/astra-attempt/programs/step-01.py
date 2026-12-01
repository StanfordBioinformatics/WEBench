# WHY: Inspect only weight tensors, edit supports, and signs; no network is run.
import numpy as np
print("W keys:", list(W.keys()))
cs = [14,15,19,10,4,6,3,12,1,17]
F = np.asarray(W["fc2_w"])
print("fc2 row norms:", np.round(np.linalg.norm(F,axis=1),4))
print("fc2 bias:", np.round(W["fc2_b"],4))
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    diff = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D,compute_uv=False)
    print(f"\nedit {j}, breed {c}, norm {np.linalg.norm(D):.6g}")
    print("row norms",np.round(np.linalg.norm(D,axis=1),5))
    print("sv",np.round(s[:8],6))
    print("target signs",np.min(D[c]),np.max(D[c]),np.sum(D[c]>0),np.sum(D[c]<0))
    print("pairwise target delta signs",np.min(diff),np.max(diff),
          np.mean(diff>=0),np.mean(diff<=0))
