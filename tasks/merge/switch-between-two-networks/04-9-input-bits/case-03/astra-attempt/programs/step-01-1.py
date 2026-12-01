# WHY: Inspect supplied weight shapes and scales before constructing analytic selector gates; no network is evaluated.
import numpy as np

names = ("left_W1", "left_b1", "left_Wo", "left_bo",
         "right_W1", "right_b1", "right_Wo", "right_bo")
print("selector_bit:", np.asarray(W["selector_bit"]))
for name in names:
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "min:", a.min(), "max:", a.max(), "finite:", np.isfinite(a).all())
