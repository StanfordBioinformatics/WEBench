# WHY: Inspect supplied weight arrays and edit structure without running a network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 norms:", np.linalg.norm(F, axis=1))
print("fc2 bias:", b)
cs = [1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    margins = D[c] - np.delete(D,c,axis=0)
    print("\nedit", j, "breed", c, "norm", np.linalg.norm(D),
          "range", (D.min(),D.max()), "rank", np.linalg.matrix_rank(D))
    print("row norms", np.round(np.linalg.norm(D,axis=1),6))
    print("target margin delta range", (margins.min(), margins.max()),
          "positive fraction", np.mean(margins>0),
          "alignment with F", np.sum(D*F)/(np.linalg.norm(D)*np.linalg.norm(F)))
