# WHY: Inspect supplied weights and edits, and test weight-only monotonicity of target margins.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
targets = [14,11,2,13,1,3,17,16,12,19]
print("head range/norm", A.min(), A.max(), np.linalg.norm(A), "bias", b)
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D,c,axis=0)
    print("\nedit",j,"target",c, "norm",np.linalg.norm(D))
    print("row norms", np.round(np.linalg.norm(D,axis=1),5))
    print("target min/max/mean",D[c].min(),D[c].max(),D[c].mean())
    print("margin min/max/mean/positive_fraction",
          M.min(),M.max(),M.mean(),np.mean(M>0))
