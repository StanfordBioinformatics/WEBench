# WHY: Inspect supplied weights and rules without evaluating any network.
import numpy as np
for name in ("source_W1", "source_b1", "source_Wo", "source_bo",
             "rule_mask", "rule_value", "rule_output"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
