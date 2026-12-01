# WHY: Inspect supplied weight arrays and edit structure using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 stats:", F.min(), F.max(), np.linalg.norm(F), "bias:", b)
cs = [14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    rownorm = np.linalg.norm(D,axis=1)
    M = D[c] - D
    sv = np.linalg.svd(D,compute_uv=False)
    print(j, "breed",c, "norm",np.linalg.norm(D),
          "range",(D.min(),D.max()),
          "row norms",np.round(rownorm,5),
          "singular",np.round(sv[:5],6),
          "target-margin range",(M.min(),M.max()),
          "target row sum",D[c].sum())
