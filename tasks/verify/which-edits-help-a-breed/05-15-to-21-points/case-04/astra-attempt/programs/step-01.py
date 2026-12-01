# WHY: Inspect only supplied weights for edit structure and coordinatewise margin signs.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 range/norm:", F.min(), F.max(), np.linalg.norm(F))
print("fc2 bias:", b)
targets = [1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D,c,axis=0)
    rn = np.linalg.norm(D,axis=1)
    print(j, "target", c, "norm", np.linalg.norm(D),
          "row norms", np.round(rn,5),
          "margin range", (M.min(),M.max()),
          "margin positive fraction", np.mean(M>0),
          "target row sum", D[c].sum())
np.savez("/work/weights.npz", **{k: np.asarray(v) for k,v in W.items()})
