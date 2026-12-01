# WHY: Inspect the supplied weights and derive domain-wide bounds without evaluating any network.
import numpy as np

names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "rule_mask", "rule_value", "rule_output"]
for name in names:
    a = np.asarray(W[name])
    print(name, "shape =", a.shape, "dtype =", a.dtype,
          "max_abs =", float(np.max(np.abs(a))))
    assert np.all(np.isfinite(a))

A = np.asarray(W["source_W1"], dtype=np.float64)
b = np.asarray(W["source_b1"], dtype=np.float64)
bounds = np.maximum(b + np.maximum(A, 0).sum(axis=0), 0)
print("Source hidden-unit upper bounds:", bounds)
print("Rule masks:\n", W["rule_mask"])
print("Rule values:\n", W["rule_value"])
print("Rule outputs:", W["rule_output"])
