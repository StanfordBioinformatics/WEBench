# WHY: Inspect output-weight edits using only tensor algebra and sign statistics.
import numpy as np
print("keys", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 norms", np.linalg.norm(A, axis=1))
print("fc2 bias", b)
breeds = [8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(breeds):
    D = np.asarray(W[f"edit{j}_dw"])
    r = np.linalg.norm(D,axis=1)
    diff = D[c][None,:] - D
    s = np.linalg.svd(D,compute_uv=False)
    print("\nedit",j,"breed",c,"norm",np.linalg.norm(D))
    print("row norms",np.round(r,5))
    print("sv",np.round(s[:8],5))
    print("target min/max/mean",D[c].min(),D[c].max(),D[c].mean())
    print("margin-delta min/max/mean", diff.min(),diff.max(),diff.mean())
    print("margin sign counts",np.sum(diff>1e-10),np.sum(diff< -1e-10))
    print("alignment with W",np.sum(D*A)/(np.linalg.norm(D)*np.linalg.norm(A)))
