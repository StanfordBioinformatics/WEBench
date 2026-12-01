# WHY: Inspect supplied weight arrays and edit structure using weight-only statistics.
import numpy as np
print(type(W))
print(list(W.keys()))
F = W["fc2_w"]
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 bias:", W["fc2_b"])
targets = [8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D = W[f"edit{j}_dw"]
    rn = np.linalg.norm(D,axis=1)
    rel = D[c]-np.mean(np.delete(D,c,axis=0),axis=0)
    print(j, "target", c, "norm", np.linalg.norm(D), "row norms", np.round(rn,4))
    print("  target contrast min/max/mean", rel.min(),rel.max(),rel.mean(),
          "positive fraction",np.mean(rel>0),
          "align fc2",np.dot(rel,F[c]-F.mean(axis=0))/(np.linalg.norm(rel)*np.linalg.norm(F[c]-F.mean(axis=0))))
