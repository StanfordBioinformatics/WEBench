# WHY: Inspect weight-only statistics and whether edits have a simple monotone structure.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2_w", F.shape, "norm", np.linalg.norm(F), "range", (F.min(), F.max()))
print("fc2_b", b)
cs = [16,19,14,17,15,12,0,2,11,13]
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - D
    s = np.linalg.svd(D, compute_uv=False)
    print("\nedit", j, "breed", c, "norm", np.linalg.norm(D), "range", (D.min(),D.max()))
    print("row norms", np.round(np.linalg.norm(D,axis=1),5))
    print("singular values", np.round(s[:10],5))
    print("target row min/max/mean", D[c].min(), D[c].max(), D[c].mean())
    print("target margin min/max/mean", M.min(), M.max(), M.sum()/19/128,
          "positive/negative", np.sum(M>1e-12), np.sum(M < -1e-12))
