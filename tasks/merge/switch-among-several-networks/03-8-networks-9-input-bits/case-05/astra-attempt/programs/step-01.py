# WHY: Inspect selector coordinates and weight-derived bounds; no network is evaluated.
import numpy as np

selectors = np.asarray(W["selector_bits"], dtype=np.int64).reshape(-1)
print("selector_bits:", selectors.tolist())
for i in range(8):
    A = np.asarray(W[f"net{i}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{i}_b1"], dtype=np.float64)
    v = np.asarray(W[f"net{i}_Wo"], dtype=np.float64)
    beta = np.asarray(W[f"net{i}_bo"], dtype=np.float64)
    lower = a + np.minimum(A, 0).sum(axis=0)
    upper = a + np.maximum(A, 0).sum(axis=0)
    print(i, "bo:", beta.tolist(),
          "preactivation_bounds:", list(zip(lower.tolist(), upper.tolist())),
          "max_abs_W1:", float(np.max(np.abs(A))),
          "max_abs_Wo:", float(np.max(np.abs(v))))
