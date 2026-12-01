# WHY: Inspect weights and derive global affine upper bounds for selector gating; no network is run.
import numpy as np

print("Keys:", sorted(W.keys()))
print("selector_bits:", np.asarray(W["selector_bits"]))
for c in range(8):
    A = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    v = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)
    beta = np.asarray(W[f"net{c}_bo"], dtype=np.float64)
    upper = a + np.maximum(A, 0.0).sum(axis=0)
    print(c, "shapes:", A.shape, a.shape, v.shape, beta.shape,
          "max_abs_weight:", max(np.max(np.abs(A)), np.max(np.abs(a)),
                                 np.max(np.abs(v)), np.max(np.abs(beta))),
          "preactivation_upper_bounds:", upper,
          "output_bias:", beta)
