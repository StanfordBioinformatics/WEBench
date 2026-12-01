# WHY: Inspect tensor shapes, numerical scales, and the selector before constructing an analytic merge.
import numpy as np

for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo",
             "selector_bit"):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "min=", a.min(), "max=", a.max())
print("selector_bit =", np.asarray(W["selector_bit"]).tolist())
