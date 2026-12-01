# WHY: Inspect supplied weights and edit margins without running any network.
import numpy as np
print("W type:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
targets = [14,11,2,13,1,3,17,16,12,19]
print("fc2 row norms:", np.round(np.linalg.norm(F,axis=1),4))
print("fc2 biases:", np.round(b,4))
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D,c,axis=0)
    sv = np.linalg.svd(D,compute_uv=False)
    print("\nedit",j,"target",c,"norm",np.linalg.norm(D),"range",D.min(),D.max())
    print("row norms",np.round(np.linalg.norm(D,axis=1),5))
    print("singular values",np.round(sv[:8],5))
    print("margin min/max",M.min(),M.max(),"negative/zero/positive",
          np.sum(M<0), np.sum(M==0),np.sum(M>0))
    print("target delta dot target fc2",D[c]@F[c],
          "all delta dot fc2",np.sum(D*F))
