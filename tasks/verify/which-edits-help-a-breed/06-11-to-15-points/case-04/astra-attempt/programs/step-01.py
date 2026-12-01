# WHY: Inspect only supplied weights and edit matrices; no network is run.
import numpy as np
from collections.abc import Mapping
print(type(W))
print(list(W.keys()))
F=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F,axis=1))
print("fc2 biases:", b)
cs=[1,12,19,16,3,6,7,14,5,13]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    s=np.linalg.svd(D, compute_uv=False)
    rel=D[c]-np.delete(D,c,axis=0)
    print("\nEDIT",j,"class",c,"norm",np.linalg.norm(D),"range",D.min(),D.max())
    print("row norms",np.round(np.linalg.norm(D,axis=1),5))
    print("singular values",np.round(s[:8],6))
    print("target relative min/max",rel.min(),rel.max(),
          "nonneg fraction",np.mean(rel>=0))
    print("target dot fc2",np.dot(D[c],F[c]),
          "full dot fc2",np.sum(D*F))
