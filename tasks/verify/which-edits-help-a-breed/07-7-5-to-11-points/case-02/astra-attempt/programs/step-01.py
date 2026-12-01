# WHY: Inspect weight-only edit structure and relative class-weight changes.
import numpy as np
print("Weight keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 row norms:", np.round(np.linalg.norm(F, axis=1), 5))
print("fc2 biases:", np.round(b, 5))
classes = [3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    rownorm = np.linalg.norm(D, axis=1)
    rel = D[c] - D
    others = np.arange(20) != c
    s = np.linalg.svd(D, compute_uv=False)
    print(f"\nedit {j} class {c}:")
    print("row norms", np.round(rownorm, 6))
    print("singular values", np.round(s[:8], 6))
    print("target min/max/mean", D[c].min(), D[c].max(), D[c].mean())
    print("target-other min/max; pos/neg fraction", rel[others].min(), rel[others].max(),
          np.mean(rel[others]>0), np.mean(rel[others]<0))
