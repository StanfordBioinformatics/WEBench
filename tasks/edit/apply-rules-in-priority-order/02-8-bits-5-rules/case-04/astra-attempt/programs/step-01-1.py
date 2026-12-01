# WHY: Inspect the supplied rules and derive global source-unit bounds from weights, without running a network.
import numpy as np

print("Available arrays:", sorted(W.keys()))
for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    if name.startswith("rule_") or name == "source_bo":
        print(a)

A = np.asarray(W["source_W1"], dtype=np.float64)
b = np.asarray(W["source_b1"], dtype=np.float64)
upper = np.maximum(0.0, b + np.maximum(A, 0.0).sum(axis=0))
print("Global source hidden-unit upper bounds:", upper)
