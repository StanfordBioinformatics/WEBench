# WHY: Inspect only the supplied weight tensors and permutation generators to identify their algebraic structure.
import numpy as np
np.set_printoptions(linewidth=220, precision=10, suppress=True)
print("Available:", list(W.keys()))
for k in ("gens", "num_damaged", "W2", "b2"):
    print(k, np.asarray(W[k]))
for u in range(36):
    print(u, "out", W["W2"][0,u], "bias", W["b1"][u], "row", W["W1"][u])
np.savez("/work/original_arrays.npz", **{k: np.asarray(W[k]) for k in W.keys()})
