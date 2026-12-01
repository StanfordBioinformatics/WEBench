# WHY: Inspect supplied weight arrays and edit geometry without running any network.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
cs = [3,9,19,8,13,14,17,12,15,1]
print("fc2 row norms:", np.linalg.norm(F,axis=1))
print("fc2 biases:", b)
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    s = np.linalg.svd(D,compute_uv=False)
    dif = D[c] - np.delete(D,c,axis=0)
    print(j, "breed",c, "norm",np.linalg.norm(D),
          "row norms",np.round(np.linalg.norm(D,axis=1),5))
    print("  singular values",np.round(s,6))
    print("  target min/max/mean", D[c].min(),D[c].max(),D[c].mean(),
          "margin min/max",dif.min(),dif.max(),
          "margin positive fraction",np.mean(dif>0))
