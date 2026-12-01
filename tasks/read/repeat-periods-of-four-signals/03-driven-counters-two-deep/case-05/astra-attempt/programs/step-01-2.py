# WHY: Read the weights, biases, initial state, and readouts to identify the network's mechanism.
import numpy as np
print("Container type:", type(W))
if hasattr(W, "keys"):
    print("Keys:", list(W.keys()))
    for name in ["W", "b", "V", "c", "h0"]:
        a = W[name]
        print(name, type(a), getattr(a, "shape", None))
        print(np.array2string(np.asarray(a), threshold=10000, max_line_width=220, precision=17))
else:
    print(W)
