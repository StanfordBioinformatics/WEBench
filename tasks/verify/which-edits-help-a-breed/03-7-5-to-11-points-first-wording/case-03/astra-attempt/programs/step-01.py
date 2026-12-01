# WHY: Inspect supplied weights and edits without evaluating any network.
import numpy as np
print("Keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 biases:", b)
breeds = [17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(breeds):
    D = np.asarray(W[f"edit{j}_dw"])
    T = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D,compute_uv=False)
    print("\nedit",j,"breed",c)
    print("row norms",np.round(np.linalg.norm(D,axis=1),6))
    print("singular values",np.round(s,6))
    print("target row min/max/mean",D[c].min(),D[c].max(),D[c].mean())
    print("relative target differences min/max, positive fraction",
          T.min(),T.max(),np.mean(T>0))
