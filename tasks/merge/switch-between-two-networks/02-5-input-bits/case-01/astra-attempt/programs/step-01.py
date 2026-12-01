# WHY: Inspect supplied parameters and their scale without evaluating either network.
import numpy as np

names = [
    "left_W1", "left_b1", "left_Wo", "left_bo",
    "right_W1", "right_b1", "right_Wo", "right_bo",
    "selector_bit",
]
for name in names:
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype)
    print(a)
