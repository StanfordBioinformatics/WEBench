# WHY: Inspect supplied weight arrays and edit structure using weights only.
import numpy as np
print("keys", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 biases", b)
print("fc2 row norms", np.linalg.norm(F, axis=1))
classes = [15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT", j, "class", c)
    print("norm", np.linalg.norm(D), "row norms", np.round(np.linalg.norm(D,axis=1),6))
    print("range", D.min(), D.max(), "nonzero", np.count_nonzero(D))
    print("target sum/min/max", D[c].sum(), D[c].min(), D[c].max())
    print("target alignment", np.dot(D[c],F[c])/(np.linalg.norm(D[c])*np.linalg.norm(F[c])+1e-30))
    diff = D[c] - np.delete(D,c,axis=0)
    print("margin min/max", diff.min(),diff.max(),
          "fraction nonnegative", np.mean(diff>=0), "fraction nonpositive",np.mean(diff<=0))
    print("singular values", np.round(np.linalg.svd(D,compute_uv=False)[:6],6))
