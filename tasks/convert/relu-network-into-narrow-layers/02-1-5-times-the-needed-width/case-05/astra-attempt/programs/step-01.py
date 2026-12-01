# WHY: Inspect supplied weights and architecture without evaluating any network inputs.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
