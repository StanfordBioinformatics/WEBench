# WHY: Inspect source weights and the selector to identify exact sharing and derive a weight-only merge.
import numpy as np
print("Available arrays:", list(W.keys()))
for k in ("selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
          "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[k])
    print(k, a.shape)
    print(a)
