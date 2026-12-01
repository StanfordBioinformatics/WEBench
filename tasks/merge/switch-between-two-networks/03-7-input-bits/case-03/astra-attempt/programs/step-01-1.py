# WHY: Inspect source tensor shapes, selector index, and weight magnitudes without running either network.
import numpy as np

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo",
             "selector_bit"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "max_abs:", float(np.max(np.abs(a))))
print("selector_bit:", np.asarray(W["selector_bit"]).tolist())
