# WHY: Inspect supplied weight arrays and edit structure using weight-only statistics.
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 biases:", b)
classes = [8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    s = np.linalg.svd(D, compute_uv=False)
    print("\nedit",j,"breed",c,"norm",np.linalg.norm(D),
          "range", (D.min(),D.max()), "mean",D.mean())
    print("row norms:", np.round(np.linalg.norm(D,axis=1),6))
    print("singular values:", np.round(s[:8],6))
    print("target mean / sign counts:", D[c].mean(), np.sum(D[c]>0),np.sum(D[c]<0))
    print("alignment with fc2:", np.sum(D*F)/(np.linalg.norm(D)*np.linalg.norm(F)))
