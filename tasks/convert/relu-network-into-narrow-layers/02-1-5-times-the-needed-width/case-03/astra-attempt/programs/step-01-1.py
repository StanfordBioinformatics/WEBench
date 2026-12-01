# WHY: Inspect supplied weights and architecture to identify algebraic structure for conversion.
import numpy as np
from pathlib import Path
np.set_printoptions(linewidth=180, precision=10, suppress=True)
print("keys", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez('/work/source_arrays.npz', **{k: np.asarray(W[k]) for k in W})
