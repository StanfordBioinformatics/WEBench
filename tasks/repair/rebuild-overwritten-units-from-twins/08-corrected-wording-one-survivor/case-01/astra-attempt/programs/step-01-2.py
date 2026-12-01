# WHY: Inspect the supplied weights and permutation generators to reconstruct symmetry orbits without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type:", type(W))
for name in ("W1", "b1", "W2", "b2", "gens", "num_damaged"):
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype)
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in ("W1","b1","W2","b2","gens","num_damaged")})
np.set_printoptions(precision=12, linewidth=220, suppress=True)
print("gens:\n", W["gens"])
print("W2:", W["W2"])
print("b2:", W["b2"])
print("num_damaged:", W["num_damaged"])
for u in range(36):
    print(u, "a=", W["W2"][0,u], "b=", W["b1"][u], "w=", W["W1"][u])
