# WHY: Inspect edit structure and target-margin coefficients using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
targets = [16,19,14,17,15,12,0,2,11,13]
F = np.asarray(W["fc2_w"])
print("fc2 bias:", W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F,axis=1))
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    norms = np.linalg.norm(D,axis=1)
    diff = D[c][None,:]-D
    others = np.arange(20)!=c
    s = np.linalg.svd(D,compute_uv=False)
    print("\nedit",j,"target",c,"norm",np.linalg.norm(D),
          "min/max",D.min(),D.max())
    print("row norms:",norms)
    print("singular values:",s[:8])
    print("target margin coefficient range:",diff[others].min(),diff[others].max(),
          "positive fraction",np.mean(diff[others]>0))
