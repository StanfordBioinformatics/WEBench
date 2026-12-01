# WHY: Inspect supplied weights and permutation generators to identify algebraic redundancy and damaged-unit candidates.
import numpy as np
print("Keys:", list(W.keys()))
np.set_printoptions(linewidth=220, precision=6, suppress=True)
for k in ["W1", "b1", "W2", "b2", "gens", "num_damaged"]:
    print(k, np.asarray(W[k]).shape)
    print(W[k])
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W.keys()})
