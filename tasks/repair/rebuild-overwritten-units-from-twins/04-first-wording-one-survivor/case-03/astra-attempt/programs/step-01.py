# WHY: Inspect only the supplied parameters and generators to identify weight-space structure.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = W[k]
    print(k, a.shape, a.dtype)
np.set_printoptions(linewidth=200, precision=8, suppress=True)
print("gens:", W["gens"])
print("W2:", W["W2"])
print("b2:", W["b2"], "num_damaged:", W["num_damaged"])
print("W1, b1:")
for i in range(40):
    print(i, W["W1"][i], W["b1"][i])
np.savez("/work/given.npz", **{k: W[k] for k in W})
