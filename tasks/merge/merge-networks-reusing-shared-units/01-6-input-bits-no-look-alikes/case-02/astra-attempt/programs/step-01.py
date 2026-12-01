# WHY: Inspect the supplied weights to identify genuinely shared hidden-unit contributions without running either network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ["selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"]:
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    print(np.array2string(a, precision=17, suppress_small=False))
