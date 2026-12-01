# WHY: Inspect the supplied tensors and derive global hidden-unit bounds
# over [0,1]^8 directly from weights; no network inputs are evaluated.
import numpy as np

for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)

upper = np.maximum(
    0.0,
    np.asarray(W["source_b1"], dtype=np.float64)
    + np.maximum(np.asarray(W["source_W1"], dtype=np.float64), 0.0).sum(axis=0)
)
print("Global source hidden-unit upper bounds:", upper)
