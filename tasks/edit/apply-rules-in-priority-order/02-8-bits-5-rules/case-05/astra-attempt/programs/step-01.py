# WHY: Inspect supplied weights and rules, and derive global activation bounds from weights only.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, "shape", a.shape, "dtype", a.dtype)
    print(a)
upper = np.maximum(0.0, np.asarray(W["source_b1"]) +
                   np.maximum(np.asarray(W["source_W1"]), 0.0).sum(axis=0))
print("Global upper bounds for source hidden activations:", upper)
