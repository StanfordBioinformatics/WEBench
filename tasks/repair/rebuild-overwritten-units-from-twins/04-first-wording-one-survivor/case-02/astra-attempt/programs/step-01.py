# WHY: Inspect the supplied tensors and generators to find weight-level symmetry and corruption patterns.
import numpy as np
print("keys:", list(W.keys()))
np.set_printoptions(linewidth=220, precision=8, suppress=True)
for name in ["W1", "b1", "W2", "b2", "gens", "num_damaged"]:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W.keys()})
