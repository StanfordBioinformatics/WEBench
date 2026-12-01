# WHY: Inspect output-weight edits and their sign structure using only supplied weights.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
print("fc2 norm", np.linalg.norm(F), "bias", np.round(W["fc2_b"], 4))
targets = [3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    norms = np.linalg.norm(D, axis=1)
    s = np.linalg.svd(D, compute_uv=False)
    M = D[c] - D
    print("\nedit", j, "class", c, "norm", np.linalg.norm(D),
          "singular", np.round(s[:6],6))
    print("row norms", np.round(norms,5))
    print("target min/max/mean", D[c].min(), D[c].max(), D[c].mean(),
          "target dot own weight", D[c]@F[c])
    print("margin element min/max", M.min(), M.max(),
          "positive/negative", np.sum(M>1e-10), np.sum(M< -1e-10))
