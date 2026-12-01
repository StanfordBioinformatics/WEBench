# WHY: Inspect supplied weights and metadata to identify weight-only algebraic transformations.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
np.set_printoptions(precision=12, suppress=True, linewidth=180)
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
