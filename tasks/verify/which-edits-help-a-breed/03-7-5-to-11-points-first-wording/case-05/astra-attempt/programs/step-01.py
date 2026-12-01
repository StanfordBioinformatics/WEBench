# WHY: Inspect output-weight edits and test simple weight-only monotonicity conditions.
import numpy as np
print("keys:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
targets = [16,19,14,17,15,12,0,2,11,13]
print("head shape", A.shape, "bias", b)
print("head norms", np.linalg.norm(A, axis=1))
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D,compute_uv=False)
    print("\nedit",j,"target",c,
          "norm",np.linalg.norm(D),
          "row norms", np.round(np.linalg.norm(D,axis=1),5))
    print("target min/max/mean",D[c].min(),D[c].max(),D[c].mean(),
          "margin min/max",M.min(),M.max(),
          "margin positive fraction",np.mean(M>0))
    print("singular values",np.round(s,6))
    print("target alignment", np.dot(D[c], A[c]),
          "head alignment",np.sum(D*A))
