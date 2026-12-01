# WHY: Inspect edit structure and target-versus-competitor weight changes.
import numpy as np
print(type(W))
print(list(W.keys()))
targets = [3,8,14,10,12,6,11,5,9,2]
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 biases:", b)
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    margins = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D, compute_uv=False)
    print("\nEDIT", j, "target", c, "norm", np.linalg.norm(D))
    print("row norms", np.round(np.linalg.norm(D,axis=1),5))
    print("target row range/mean", D[c].min(), D[c].max(), D[c].mean())
    print("margin range/mean/positive fraction", margins.min(), margins.max(), margins.mean(), np.mean(margins>0))
    print("singular values", np.round(s[:8],6))
