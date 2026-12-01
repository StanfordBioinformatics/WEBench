# WHY: Inspect output-weight edits and their effects on margins over nonnegative head features, without running a network.
import numpy as np
print("W type:", type(W))
print("arrays:", list(W.keys()))
A = W["fc2_w"]
b = W["fc2_b"]
print("fc2_w range/norm:", A.min(), A.max(), np.linalg.norm(A))
print("fc2_b:", b)
classes = [3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(classes):
    D = W[f"edit{j}_dw"]
    M = D[c] - D
    print("\nedit", j, "class", c, "norm", np.linalg.norm(D),
          "nonzero", np.count_nonzero(D))
    print("row norms", np.round(np.linalg.norm(D,axis=1),4))
    print("target min/max/mean", D[c].min(), D[c].max(), D[c].mean())
    print("margin min/max", M.min(), M.max(),
          "positive/negative", np.count_nonzero(M>1e-10), np.count_nonzero(M < -1e-10))
