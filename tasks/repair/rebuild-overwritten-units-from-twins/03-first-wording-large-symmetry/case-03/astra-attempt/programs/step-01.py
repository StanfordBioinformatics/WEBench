# WHY: Inspect the supplied weight tensors and permutation generators; this is weight-only analysis.
import numpy as np
print("keys:", list(W.keys()))
for key in ("W1", "b1", "W2", "b2", "gens", "num_damaged"):
    a = np.asarray(W[key])
    print(key, a.shape)
    print(a)
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W})
