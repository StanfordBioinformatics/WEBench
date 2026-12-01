# WHY: Inspect supplied weights and edits only; no network evaluation.
import numpy as np
print("W type:", type(W))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2_w shape/norm/range:", A.shape, np.linalg.norm(A), A.min(), A.max())
print("fc2_b:", b)
targets = [14, 15, 19, 10, 4, 6, 3, 12, 1, 17]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    rownorm = np.linalg.norm(D, axis=1)
    print("\nedit",j,"target",c,"norm",np.linalg.norm(D),"range",D.min(),D.max())
    print("row norms:", np.round(rownorm,6))
    M = D[c] - D
    print("target-vs-other delta signs:",
          [(k, int(np.sum(M[k]>1e-10)), int(np.sum(M[k]<-1e-10)),
            float(M[k].min()),float(M[k].max()))
           for k in range(20) if rownorm[k]>1e-10 or k==c])
