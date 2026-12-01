# WHY: Inspect supplied weight arrays and architecture; no network evaluation.
import numpy as np
np.set_printoptions(linewidth=180, precision=9, suppress=True)
print("keys", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
