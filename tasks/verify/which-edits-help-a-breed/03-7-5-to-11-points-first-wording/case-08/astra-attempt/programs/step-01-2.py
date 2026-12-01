# WHY: Inspect the edits using only weights, including whether each change has a componentwise monotone effect on its target margins.
import numpy as np
A = np.asarray(W["fc2_w"])
cs = [8,17,3,9,19,0,13,11,12,15]
print("fc2 range and norm:", A.min(), A.max(), np.linalg.norm(A))
print("fc2 biases:", np.asarray(W["fc2_b"]))
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c][None,:] - D
    print("edit", j, "breed", c,
          "norm", np.linalg.norm(D),
          "nonzero", np.count_nonzero(D),
          "row norms", np.round(np.linalg.norm(D, axis=1), 5),
          "target range", (D[c].min(), D[c].max()),
          "margin range", (M.min(), M.max()),
          "positive/negative margins", (np.sum(M > 0), np.sum(M < 0)))
