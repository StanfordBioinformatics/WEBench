# WHY: Inspect the supplied weights and rules without evaluating the network.
import numpy as np

print("Available arrays:", list(W.keys()))
for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, "shape =", a.shape, "dtype =", a.dtype)
    print(a)
