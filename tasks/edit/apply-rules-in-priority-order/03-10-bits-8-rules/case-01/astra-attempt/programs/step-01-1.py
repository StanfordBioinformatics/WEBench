# WHY: Inspect supplied weights and rules, and derive global activation bounds without running a network.
import numpy as np

for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    print(a)

A = np.asarray(W["source_W1"], dtype=np.float64)
b = np.asarray(W["source_b1"], dtype=np.float64)
bounds = np.maximum(b + np.maximum(A, 0.0).sum(axis=0), 0.0)
print("Global source hidden-activation upper bounds:", bounds)
