# WHY: Inspect weight-only edit structure, support, and alignment with the named output rows.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
print("fc2 row norms", np.linalg.norm(F, axis=1))
print("fc2 biases", W["fc2_b"])
targets = [8,17,3,15,19,14,18,1,16,2]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    s = np.linalg.svd(D, compute_uv=False)
    rn = np.linalg.norm(D, axis=1)
    print("\nEDIT", j, "target", c)
    print("norm", np.linalg.norm(D), "singular values", s[:8])
    print("row norms", np.round(rn, 6))
    print("target min/max/sum", D[c].min(), D[c].max(), D[c].sum())
    print("target alignment", np.dot(D[c],F[c])/(np.linalg.norm(D[c])*np.linalg.norm(F[c])))
    print("full alignment", np.sum(D*F)/(np.linalg.norm(D)*np.linalg.norm(F)))
