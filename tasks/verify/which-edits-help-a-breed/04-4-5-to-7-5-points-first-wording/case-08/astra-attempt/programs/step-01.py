# WHY: Inspect supplied weight arrays and edit structure using weight-only statistics.
import numpy as np
print(type(W))
print(list(W.keys()))
C = [8,17,3,9,19,0,13,11,12,15]
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 norm", np.linalg.norm(A), "bias", b)
for j,c in enumerate(C):
    D = np.asarray(W[f"edit{j}_dw"])
    sv = np.linalg.svd(D, compute_uv=False)
    print("\nedit",j,"target",c,"norm",np.linalg.norm(D),
          "singular",np.round(sv[:8],6))
    print("row norms", np.round(np.linalg.norm(D,axis=1),5))
    print("target range/mean",D[c].min(),D[c].max(),D[c].mean(),
          "target weight alignment",np.dot(D[c],A[c]))
    M = D[c] - D
    print("margin entries min,max",M.min(),M.max(),
          "negative/positive",np.sum(M < -1e-10),np.sum(M > 1e-10))
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
