# WHY: Inspect supplied tensors and derive global hidden-unit bounds from weights,
# without evaluating the network on any input.
import numpy as np

for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype,
          "finite:", bool(np.isfinite(a).all()))

A = np.asarray(W["source_W1"], dtype=np.float64)
b = np.asarray(W["source_b1"], dtype=np.float64)
upper = np.maximum(0.0, b + np.maximum(A, 0.0).sum(axis=0))
print("Source hidden interval upper bounds:", upper)
print("Source output weights:", np.asarray(W["source_Wo"]).ravel())
print("Source output bias:", np.asarray(W["source_bo"]))
print("Rule masks:\n", np.asarray(W["rule_mask"]))
print("Rule values:\n", np.asarray(W["rule_value"]))
print("Rule outputs:", np.asarray(W["rule_output"]))
