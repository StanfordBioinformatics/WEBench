# WHY: Inspect only supplied weight tensors, edit support, and singular values; no network is run.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 biases:", b)
classes = [1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c][None,:] - D
    s = np.linalg.svd(D, compute_uv=False)
    print("\nedit", j, "class", c)
    print("row norms:", np.round(np.linalg.norm(D,axis=1),5))
    print("singular values:", np.round(s,6))
    print("target row min/max/mean:", D[c].min(), D[c].max(), D[c].mean())
    print("margin delta min/max:", M.min(), M.max(), "nonnegative fraction", np.mean(M>=0))
    print("target alignment fc2:", np.dot(D[c],F[c]), "all alignment",np.sum(D*F))
