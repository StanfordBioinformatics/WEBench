# WHY: Inspect supplied arrays and edit statistics without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 norms", np.linalg.norm(F, axis=1))
print("fc2 bias", b)
cs = [17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    s = np.linalg.svd(D, compute_uv=False)
    print(j, "breed",c, "norm",np.linalg.norm(D),
          "row norms",np.round(np.linalg.norm(D,axis=1),5),
          "singular",np.round(s[:6],6),
          "range", (D.min(),D.max()),
          "target sum",D[c].sum())
