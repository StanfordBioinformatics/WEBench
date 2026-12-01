# WHY: Inspect the supplied weights and permutation to identify exact orbit constraints.
import numpy as np
from pathlib import Path

print("Available tensors:", list(W.keys()))
for k in ("W1", "b1", "W2", "b2", "gens", "num_damaged"):
    a = np.asarray(W[k])
    print(k, "shape", a.shape)
    if k != "W1":
        print(a)
np.savez("/work/given.npz", **{k: np.asarray(W[k]) for k in W.keys()})
A = np.asarray(W["W1"])
b = np.asarray(W["b1"])
v = np.asarray(W["W2"])[0]
R = np.abs(v)[:, None] * A
c = np.abs(v) * b
np.set_printoptions(linewidth=220, precision=12, suppress=True)
for u in range(len(b)):
    print("unit", u, "out", v[u], "bias", b[u], "scaled_bias", c[u], "scaled_row", R[u])
