# WHY: Inspect the supplied weight tensors to identify algebraic redundancies and scaling structure.
import numpy as np
np.set_printoptions(precision=12, suppress=True, linewidth=180)
print("W keys:", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
