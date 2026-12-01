# WHY: Inspect supplied weights and architecture, without evaluating either network.
import numpy as np
np.set_printoptions(linewidth=180, precision=10, suppress=True)
print("keys", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez('/work/source_arrays.npz', **{k: np.asarray(W[k]) for k in W})
