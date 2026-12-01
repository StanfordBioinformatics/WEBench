# WHY: Inspect supplied weights and permutation generators for an algebraic repair.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("W1", "b1", "W2", "b2", "gens", "num_damaged"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
    print(a)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
