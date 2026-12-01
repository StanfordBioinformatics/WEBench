# WHY: Inspect output-weight edits and their signs using weights only; no network is run.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = W["fc2_w"]
B = W["fc2_b"]
targets = [3, 9, 19, 8, 13, 14, 17, 12, 15, 1]
print("fc2 row norms:", np.round(np.linalg.norm(F, axis=1), 4))
print("fc2 biases:", np.round(B, 4))
for j, c in enumerate(targets):
    D = W[f"edit{j}_dw"]
    R = D[c] - np.delete(D, c, axis=0)
    print(j, "target", c, "norm", np.linalg.norm(D),
          "row norms", np.round(np.linalg.norm(D, axis=1), 4))
    print(" target min/max/mean:", D[c].min(), D[c].max(), D[c].mean(),
          "margin min/max:", R.min(), R.max(),
          "positive fraction:", np.mean(R > 0))
