# WHY: Inspect the supplied weights and architecture without evaluating any network.
import numpy as np
np.set_printoptions(linewidth=180, precision=10, suppress=True)
print("keys", list(W.keys()))
for key in W:
    print(key, np.asarray(W[key]).shape)
    print(W[key])
np.savez("/work/source_weights.npz", **{key: np.asarray(W[key]) for key in W})
