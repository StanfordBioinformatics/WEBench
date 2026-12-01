# WHY: Inspect the supplied weights and selector coordinates without evaluating any network.
import numpy as np

print("Arrays:", sorted(W.keys()))
print("selector_bits:", np.asarray(W["selector_bits"]))
for c in range(4):
    print(f"net{c}:")
    for name in ("W1", "b1", "Wo", "bo"):
        a = np.asarray(W[f"net{c}_{name}"])
        print(name, "shape", a.shape, "values", a)
