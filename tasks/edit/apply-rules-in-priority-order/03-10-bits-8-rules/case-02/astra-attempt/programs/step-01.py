# WHY: Inspect supplied weights and rules, and derive global hidden-unit bounds
# directly from weights without evaluating any network on inputs.
import numpy as np

for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, "shape:", a.shape, "dtype:", a.dtype)
    assert np.all(np.isfinite(a))

A = np.asarray(W["source_W1"], dtype=np.float64)
b = np.asarray(W["source_b1"], dtype=np.float64)
U = np.maximum(0.0, b + np.maximum(A, 0.0).sum(axis=0))
print("Source hidden-unit upper bounds:", U)
print("Source output weights:", np.asarray(W["source_Wo"]).ravel())
print("Source output bias:", np.asarray(W["source_bo"]))
print("Rule masks:\n", np.asarray(W["rule_mask"]))
print("Rule values:\n", np.asarray(W["rule_value"]))
print("Rule outputs:", np.asarray(W["rule_output"]))
assert np.all(np.isin(W["rule_mask"], [0, 1]))
assert np.all(np.isin(np.asarray(W["rule_value"])[np.asarray(W["rule_mask"]) == 1], [0, 1]))
