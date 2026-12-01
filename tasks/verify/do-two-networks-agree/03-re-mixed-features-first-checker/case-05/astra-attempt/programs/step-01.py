# WHY: Inspect the supplied weight arrays and their structure without evaluating a network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()),
          "nonzero", np.count_nonzero(a), "unique", len(np.unique(a)))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k: np.asarray(W[k]) for k in W})
