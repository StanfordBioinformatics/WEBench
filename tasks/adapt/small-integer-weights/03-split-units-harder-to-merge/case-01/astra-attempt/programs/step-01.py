# WHY: Inspect supplied weights and metadata to identify algebraic integer gauges and redundant units.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=180)
print("Keys:", list(W.keys()))
for name in W:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
