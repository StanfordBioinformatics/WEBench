# WHY: Inspect the supplied weights and edit structure without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
F = W["fc2_w"]
b = W["fc2_b"]
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 biases:", b)
classes = [8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(classes):
    D = W[f"edit{j}_dw"]
    s = np.linalg.svd(D, compute_uv=False)
    print("\nedit", j, "class", c, "norm", np.linalg.norm(D),
          "singular values", s[:6])
    print("row norms", np.round(np.linalg.norm(D,axis=1),5))
    print("target min/max/mean", D[c].min(), D[c].max(), D[c].mean(),
          "positive entries", np.sum(D[c] > 0))
    M = D[c] - D
    print("relative-to-rivals min/max", M.min(), M.max(),
          "nonnegative", np.all(M>=0), "nonpositive", np.all(M<=0))
