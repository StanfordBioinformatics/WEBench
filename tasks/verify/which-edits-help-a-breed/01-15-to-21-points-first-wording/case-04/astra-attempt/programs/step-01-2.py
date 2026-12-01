# WHY: Inspect edit structure and alignment without running any network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
targets = [1,12,19,16,3,6,7,14,5,13]
print("fc2 row norms:", np.round(np.linalg.norm(F,axis=1),5))
print("fc2 biases:", np.round(W["fc2_b"],5))
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    s = np.linalg.svd(D, compute_uv=False)
    print(f"edit {j}, target {c}, norm {np.linalg.norm(D):.6g}")
    print("row norms:", np.round(np.linalg.norm(D,axis=1),5))
    print("singular values:", np.round(s,6))
    print("target min/max/mean:", D[c].min(), D[c].max(), D[c].mean())
    print("target dot original:", np.dot(D[c],F[c]))
