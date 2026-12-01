# WHY: Inspect supplied weights and selector without evaluating either network.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("Available arrays:", list(W.keys()))
for name in ["selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"]:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
