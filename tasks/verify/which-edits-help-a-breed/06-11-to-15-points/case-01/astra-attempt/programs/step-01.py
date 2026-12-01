# WHY: Inspect supplied weight arrays and edit structure using weight-only statistics.
import numpy as np
print("Names:", sorted(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 range/norm:", F.min(), F.max(), np.linalg.norm(F))
print("fc2 bias:", b)
cs = [8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    rn = np.linalg.norm(D, axis=1)
    s = np.linalg.svd(D, compute_uv=False)
    M = D[c] - D
    print("\nedit",j,"breed",c,"norm",np.linalg.norm(D),"range",D.min(),D.max())
    print("row norms",np.round(rn,5))
    print("singular vals",np.round(s[:8],6))
    print("target row sum/mean/alignment:",D[c].sum(),D[c].mean(),np.dot(D[c],F[c]))
    print("target-minus-others min,max:",M.min(),M.max())
