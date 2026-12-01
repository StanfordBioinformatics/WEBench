# WHY: Inspect selector coordinates and weight-derived bounds before constructing exact routing.
import numpy as np

print("selector_bits:", W["selector_bits"])
for c in range(8):
    A = W[f"net{c}_W1"]
    a = W[f"net{c}_b1"]
    v = W[f"net{c}_Wo"]
    beta = W[f"net{c}_bo"]
    upper = a + np.maximum(A, 0.0).sum(axis=0)
    print(f"net{c}: W1_shape={A.shape}, preactivation_upper={upper}, "
          f"max_abs_Wo={np.max(np.abs(v))}, bo={beta}")
