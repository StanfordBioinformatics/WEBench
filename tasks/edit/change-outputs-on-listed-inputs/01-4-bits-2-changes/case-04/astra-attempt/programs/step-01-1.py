# WHY: Inspect the supplied weights and edit specifications, and enumerate the Boolean domain without evaluating any network.
import numpy as np
from itertools import product

names = ["source_W1", "source_b1", "source_Wo", "source_bo",
         "edit_inputs", "edit_targets"]
for name in names:
    print(name, np.asarray(W[name]))

np.savez("/work/supplied.npz", **{name: np.asarray(W[name]) for name in names})
domain = np.array(list(product([0.0, 1.0], repeat=4)), dtype=np.float64)
np.save("/work/domain.npy", domain)
print("Boolean domain, in row order:")
print(domain)
