# WHY: Inspect supplied weights and edit structure without evaluating any network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("head row norms:", np.linalg.norm(F, axis=1))
print("head biases:", b)
cs = [17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    margins = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D, compute_uv=False)
    print("\nedit",j,"breed",c,"norm",np.linalg.norm(D))
    print("row norms:", np.round(np.linalg.norm(D,axis=1),5))
    print("singular values:", np.round(s[:8],5))
    print("target min/max/mean:", D[c].min(),D[c].max(),D[c].mean(),
          "margin min/max:",margins.min(),margins.max())
    print("target alignment with head:", np.dot(D[c],F[c]),
          "positive margin fraction:",np.mean(margins>=0))
