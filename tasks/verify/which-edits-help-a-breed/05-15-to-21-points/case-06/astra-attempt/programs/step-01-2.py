# WHY: Inspect output weights and edit structure using weight-only statistics.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 row norms:", np.round(np.linalg.norm(F, axis=1),4))
print("fc2 bias:", np.round(b,4))
cs=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rn=np.linalg.norm(D,axis=1)
    diff=D[c]-np.delete(D,c,axis=0)
    print(j,"class",c,"norm",np.linalg.norm(D),"row norms",np.round(rn,4))
    print(" range",D.min(),D.max(),"target range",D[c].min(),D[c].max(),
          "pairwise range",diff.min(),diff.max(),
          "nonnegative fraction",np.mean(diff>=0))
