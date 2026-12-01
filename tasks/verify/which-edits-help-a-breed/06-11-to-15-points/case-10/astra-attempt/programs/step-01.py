# WHY: Inspect weight-only edit structure and signs of target-versus-competitor margin changes.
import numpy as np
print(type(W))
print(list(W.keys()))
F = W["fc2_w"]
b = W["fc2_b"]
targets = [14,11,2,13,1,3,17,16,12,19]
print("fc2 norms", np.linalg.norm(F, axis=1))
print("fc2 biases", b)
print("fc1 bias range", W["fc1_b"].min(), W["fc1_b"].max())
for j,c in enumerate(targets):
    D = W[f"edit{j}_dw"]
    M = D[c] - np.delete(D,c,axis=0)
    print("\nEDIT",j,"target",c, "norm",np.linalg.norm(D))
    print("row norms", np.round(np.linalg.norm(D,axis=1),5))
    print("D range",D.min(),D.max(),"target sum",D[c].sum())
    print("margin delta range",M.min(),M.max(), "pos fraction",np.mean(M>0))
    print("alignment fc2",np.sum(D*F), "target alignment",D[c]@F[c])
    print("singular values",np.round(np.linalg.svd(D,compute_uv=False)[:8],6))
