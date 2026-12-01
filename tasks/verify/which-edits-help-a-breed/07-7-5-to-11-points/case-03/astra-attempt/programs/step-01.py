# WHY: Inspect weight-only edit structure, sparsity, rank, and target-row alignment.
import numpy as np
print("W keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
targets = [17,13,2,7,18,4,0,12,14,8]
print("fc2 row norms:", np.round(np.linalg.norm(F, axis=1), 4))
print("fc2 biases:", np.round(W["fc2_b"], 4))
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    sv = np.linalg.svd(D, compute_uv=False)
    rn = np.linalg.norm(D, axis=1)
    print("\nedit",j,"target",c)
    print("range/mean/norm:", D.min(), D.max(), D.mean(), np.linalg.norm(D))
    print("row norms:", np.round(rn,5))
    print("singular values:", np.round(sv,5))
    print("target + / - / zero:", np.sum(D[c]>0), np.sum(D[c]<0), np.sum(D[c]==0))
    print("target sum, alignment with own row, centered own row:",
          D[c].sum(), D[c]@F[c], D[c]@(F[c]-F.mean(axis=0)))
