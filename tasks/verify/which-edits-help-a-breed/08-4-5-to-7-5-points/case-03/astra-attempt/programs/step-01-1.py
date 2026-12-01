# WHY: Inspect supplied weights and edit structure using only array statistics.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 stats:", F.min(), F.max(), np.linalg.norm(F))
print("fc2 bias:", b)
targets = [17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    rn = np.linalg.norm(D,axis=1)
    margin = D[c] - np.delete(D,c,axis=0)
    print(j, "target",c, "norm",np.linalg.norm(D),
          "row norms",np.round(rn,5),
          "margin min/max",margin.min(),margin.max(),
          "positive fraction",np.mean(margin>0),
          "negative fraction",np.mean(margin<0))
