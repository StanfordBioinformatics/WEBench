# WHY: Inspect supplied weight tensors and the selector without evaluating either network.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for side in ("left", "right"):
    for part in ("W1", "b1", "Wo", "bo"):
        key = f"{side}_{part}"
        print(key, np.asarray(W[key]).shape)
        print(np.asarray(W[key]))
print("selector_bit:", np.asarray(W["selector_bit"]))
