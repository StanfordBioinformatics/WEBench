# WHY: Inspect supplied weight tensors and the selector without evaluating either network.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ("selector_bit", "left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    print(name)
    print(np.asarray(W[name]))
