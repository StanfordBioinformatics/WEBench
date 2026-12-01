# WHY: Inspect supplied weight arrays and edit structure without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
classes = [3,8,14,10,12,6,11,5,9,2]
print("fc2 range, norm:", A.min(), A.max(), np.linalg.norm(A))
print("fc2 bias:", b)
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    rel = D[c][None,:] - D
    print(j, "class",c,"norm",np.linalg.norm(D),
          "rows",np.round(np.linalg.norm(D,axis=1),4),
          "range",(D.min(),D.max()),
          "target-relative signs",np.sum(rel>1e-10),np.sum(rel<-1e-10))
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
