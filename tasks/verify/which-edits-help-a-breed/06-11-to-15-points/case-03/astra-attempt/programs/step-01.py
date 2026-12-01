# WHY: Inspect weight-only edit structure and target-row signs for possible monotonic effects.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
targets = [17,13,2,7,18,4,0,12,14,8]
print("fc2 range/norm:", F.min(), F.max(), np.linalg.norm(F))
print("fc2 bias:", b)
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    margins = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D,compute_uv=False)
    print(j, "target", c, "norm",np.linalg.norm(D),
          "row norms", np.round(np.linalg.norm(D,axis=1),5))
    print("  sv:",np.round(s[:8],6),
          "target +/-:",np.sum(D[c]>0),np.sum(D[c]<0),
          "margin range:",margins.min(),margins.max(),
          "cos target:",np.dot(D[c],F[c])/(np.linalg.norm(D[c])*np.linalg.norm(F[c])))
