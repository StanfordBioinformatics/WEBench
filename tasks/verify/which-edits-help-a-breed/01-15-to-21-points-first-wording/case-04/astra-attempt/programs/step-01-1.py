# WHY: Inspect supplied weight arrays and edit structure using weight-only computations.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
targets = [1,12,19,16,3,6,7,14,5,13]
print("fc2 row norms:", np.round(np.linalg.norm(F,axis=1),5))
print("fc2 biases:", np.round(b,5))
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    s = np.linalg.svd(D, compute_uv=False)
    rn = np.linalg.norm(D,axis=1)
    print(f"edit {j} target {c}: norm {np.linalg.norm(D):.6g}")
    print(" row norms:", np.round(rn,5))
    print(" singular values:", np.round(s,6))
    print(" target min/max/mean:", D[c].min(),D[c].max(),D[c].mean(),
          " target dot F:", np.dot(D[c],F[c]))
