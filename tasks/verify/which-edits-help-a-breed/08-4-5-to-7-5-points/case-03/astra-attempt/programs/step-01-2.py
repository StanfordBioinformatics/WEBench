# WHY: Inspect supplied output weights and edit structure without evaluating a network.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
print("fc2 stats:", F.min(), F.max(), np.linalg.norm(F))
print("fc2 bias:", np.asarray(W["fc2_b"]))
targets = [17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    margin = D[c] - np.delete(D,c,axis=0)
    print(j, "target", c, "norm", np.linalg.norm(D),
          "row norms", np.round(np.linalg.norm(D,axis=1),5),
          "margin min/max", margin.min(), margin.max(),
          "positive fraction", np.mean(margin>0),
          "negative fraction", np.mean(margin<0))
