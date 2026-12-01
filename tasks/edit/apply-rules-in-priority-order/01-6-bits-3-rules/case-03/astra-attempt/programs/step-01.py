# WHY: Inspect supplied weights and rule tensors without evaluating any network.
import numpy as np

for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, "shape=", a.shape, "dtype=", a.dtype)
    print(a)
