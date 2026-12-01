# WHY: Inspect output weights and edits using weight-only statistics and nonnegative-head margin bounds.
import numpy as np
print(type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 row norms:", np.round(np.linalg.norm(F, axis=1), 4))
print("fc2 bias:", np.round(b, 4))
targets = [8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D, c, axis=0)
    sv = np.linalg.svd(D, compute_uv=False)
    print(f"\nedit {j} target {c}")
    print("row norms", np.round(np.linalg.norm(D,axis=1),4))
    print("singular values", np.round(sv[:8],5))
    print("target min/max/mean", D[c].min(),D[c].max(),D[c].mean())
    print("margin min/max/mean; positive fraction", M.min(),M.max(),M.mean(),np.mean(M>=0))
    print("alignment with F", np.sum(D*F)/(np.linalg.norm(D)*np.linalg.norm(F)))
