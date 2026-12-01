# WHY: Inspect the supplied weights and selector coordinates to construct an exact analytic merge.
import numpy as np

print("selector_bits:", np.asarray(W["selector_bits"]))
for i in range(4):
    for suffix in ("W1", "b1", "Wo", "bo"):
        name = f"net{i}_{suffix}"
        print(name, np.asarray(W[name]))
