# WHY: Inspect the supplied weights and architecture without evaluating either network.
import numpy as np
np.set_printoptions(precision=10, linewidth=180, suppress=True)
print("keys:", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(W[k])
np.savez("/work/supplied.npz", **{k: np.asarray(W[k]) for k in W})
