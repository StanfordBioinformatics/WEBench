# WHY: Inspect the supplied weights and selector to construct analytic gates; no network is evaluated.
import numpy as np

for name in ("selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)
